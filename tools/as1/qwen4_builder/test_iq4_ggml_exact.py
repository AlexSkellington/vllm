#!/usr/bin/env python3
"""test_iq4_ggml_exact.py (Claude Duet, 2026-12-13): byte-for-byte check of iq4_ggml.py against llama.cpp's own C
quantizer, compiled from a llama.cpp checkout.

usage: test_iq4_ggml_exact.py LLAMA_CPP_DIR [LLAMA_CPP_DIR ...] [--rows N] [--seeds N] [--fma-too]
For each checkout it compiles ggml/src/ggml-quants.c alone into a shared library (gcc -O3, x86-64 baseline: no FMA,
as llama.cpp's CMake builds ggml-base), and with --fma-too a second one with -march=haswell (GCC contracts a*b+c into
FMA), then quantizes random and adversarial tensors with quantize_iq4_xs / quantize_iq4_nl and compares every byte
with iq4_ggml.pack_iq4_xs / pack_iq4_nl (fma=False / fma=True). Exit status 1 on any mismatch."""

import argparse
import ctypes
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iq4_ggml as g  # noqa: E402

HARNESS = r"""
#include "ggml-quants.c"
#include <stdio.h>
#include <stdlib.h>
void ggml_abort(const char * file, int line, const char * fmt, ...) { (void)fmt; fprintf(stderr, "abort %s:%d\n", file, line); abort(); }
size_t ggml_row_size(enum ggml_type t, int64_t ne) { (void)t; (void)ne; abort(); }
const char * ggml_type_name(enum ggml_type t) { (void)t; return "?"; }
size_t ggml_type_size(enum ggml_type t) { (void)t; abort(); }
"""


def build(src, out, march):
    src = Path(src) / "ggml"
    h = out.with_suffix(".c")
    h.write_text(HARNESS)
    cmd = ["gcc", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-std=gnu11", f"-I{src}/include", f"-I{src}/src", str(h),
           "-o", str(out), "-lm"] + ([f"-march={march}"] if march else [])
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(out))
    for name in ("quantize_iq4_xs", "quantize_iq4_nl"):
        f = getattr(lib, name)
        f.restype = ctypes.c_size_t
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    return lib


def c_quant(lib, kind, x, qw):
    x = np.ascontiguousarray(x, dtype=np.float32)
    R, K = x.shape
    bpb, wpb = (136, 256) if kind == "xs" else (18, 32)
    out = np.zeros((R, K // wpb * bpb), dtype=np.uint8)
    qp = None
    if qw is not None:
        qw = np.ascontiguousarray(qw, dtype=np.float32)
        qp = qw.ctypes.data
    getattr(lib, f"quantize_iq4_{kind}")(x.ctypes.data, out.ctypes.data, R, K, qp)
    return out


def py_quant(kind, x, qw, fma):
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    qt = None if qw is None else torch.from_numpy(np.ascontiguousarray(qw, dtype=np.float32))
    if kind == "xs":
        return g.pack_iq4_xs(g.quantize_iq4_xs(xt, qt, fma=fma)).numpy()
    return g.pack_iq4_nl(g.quantize_iq4_nl(xt, qt, fma=fma)).numpy()


def cases(rows, seeds):
    """(name, x [R, K], importance [K] or None). Expert-like shapes plus edge cases."""
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        K = (2048, 512)[seed % 2]
        x = rng.standard_t(4, size=(rows, K)).astype(np.float32) * np.float32(0.02)
        x *= rng.lognormal(0, 0.5, size=(rows, 1)).astype(np.float32)
        imp = rng.lognormal(-3, 2, size=K).astype(np.float32)
        yield f"t4-imatrix s{seed} K{K}", x, imp
        imp0 = imp.copy()
        imp0[rng.random(K) < 0.2] = 0                       # zero entries in an observed expert
        imp0[64:96] = 0                                      # a whole 32-block with zero importance
        imp0[256:512] = 0 if K >= 512 else imp0[256:512]     # a whole super-block
        yield f"t4-imatrix-zeros s{seed}", x, imp0
        yield f"t4-ones(unobserved) s{seed}", x, np.ones(K, np.float32)
        yield f"t4-no-imatrix s{seed}", x, None
        bf = torch.from_numpy(x).to(torch.bfloat16).float().numpy()   # BF16-sourced values, like the checkpoint
        yield f"bf16-src s{seed}", bf, imp
    rng = np.random.default_rng(1234)
    K = 1024
    x = (rng.standard_normal((rows, K)) * 0.03).astype(np.float32)
    x[0] = 0                                                 # all-zero row (d = -0.0 path)
    x[1, :32] = 0                                            # zero block next to normal ones
    x[2, :] = 1e-16                                          # below GROUP_MAX_EPS
    x[3, :] = 0.5                                            # constant row
    x[4, ::2] *= -1
    x[5, :32] = np.linspace(-1, 1, 32, dtype=np.float32)
    x[6, :32] = 0.25; x[6, 5] = -0.25                        # tie in |max|: first wins
    x[7] = np.round(x[7] * 127 / np.abs(x[7]).max()) / 127   # values on the codebook grid
    x[8, :] = rng.choice(np.array(g.KVALUES_IQ4NL, np.float32), K) / 127   # exact levels
    x[9] *= 1e-30                                            # tiny (denormal products)
    x[10] *= 1e4
    x[11, :] = 0; x[11, 7] = 3.0                             # one spike per row
    mids = np.array([(a + b) / 2 for a, b in zip(g.KVALUES_IQ4NL, g.KVALUES_IQ4NL[1:])], np.float32)
    x[12, :] = rng.choice(mids, K) / 127                     # values on midpoints
    x[13, :] = rng.integers(-8, 9, K).astype(np.float32)     # small integers
    imp = rng.lognormal(0, 3, K).astype(np.float32)
    imp[rng.random(K) < 0.3] = 0
    yield "adversarial imatrix", x, imp
    yield "adversarial ones", x, np.ones(K, np.float32)
    yield "adversarial none", x, None
    yield "adversarial all-zero importance", x, np.zeros(K, np.float32)
    imp2 = np.zeros(K, np.float32); imp2[::97] = 1.0
    yield "adversarial sparse importance", x, imp2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp", nargs="+")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--fma-too", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        libs = []
        for i, src in enumerate(a.llama_cpp):
            libs.append((f"{src} (no FMA)", build(src, Path(tmp) / f"q{i}.so", None), False))
            if a.fma_too:
                libs.append((f"{src} (FMA)", build(src, Path(tmp) / f"q{i}f.so", "haswell"), True))
        all_cases = list(cases(a.rows, a.seeds))
        for name, lib, fma in libs:
            n_bytes = n_cases = lib_bad = 0
            t_py = 0.0
            for cname, x, qw in all_cases:
                for kind in ("xs", "nl"):
                    ref = c_quant(lib, kind, x, qw)
                    t0 = time.time()
                    got = py_quant(kind, x, qw, fma)
                    t_py += time.time() - t0
                    n_cases += 1
                    n_bytes += ref.size
                    if not np.array_equal(ref, got):
                        bad += 1
                        lib_bad += 1
                        rows = np.nonzero((ref != got).any(1))[0]
                        print(f"MISMATCH {name} {kind} {cname}: {len(rows)} rows differ, first {rows[:5]}")
            print(f"{name}: {n_cases} cases, {n_bytes} bytes compared, mismatching cases {lib_bad}, torch {t_py:.1f} s",
                  flush=True)
    print("ALL BIT-EXACT" if bad == 0 else f"FAILED: {bad} mismatching cases")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
