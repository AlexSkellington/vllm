#!/usr/bin/env python3
"""test_gguf_out.py (Claude Duet, 2026-12-13): GPTQ results -> llama.cpp GGUF, checked with ggml's own C.

usage: test_gguf_out.py LLAMA_CPP_DIR
Compiles ggml/src/ggml-quants.c from that checkout (as test_iq4_ggml_exact.py does), builds a small source GGUF with
the gguf-py of the same checkout (metadata of several types, an F32 tensor, an F16 tensor, IQ4_XS / Q8_0 expert
tensors in both the separate and the fused gate_up layout), replaces the expert tensors with GPTQ IQ4_XS and IQ4_NL
blocks, and checks: (1) ggml's dequantize_row_iq4_xs / dequantize_row_iq4_nl of the written bytes equals the GPTQ
result's own dequantization exactly (fp32), (2) every metadata key and every other tensor is copied unchanged,
(3) logical shapes and order unchanged. Exit status 1 on any failure."""

import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TOOLS))

HARNESS = r"""
#include "ggml-quants.c"
#include <stdio.h>
#include <stdlib.h>
void ggml_abort(const char * file, int line, const char * fmt, ...) { (void)fmt; fprintf(stderr, "abort %s:%d\n", file, line); abort(); }
size_t ggml_row_size(enum ggml_type t, int64_t ne) { (void)t; (void)ne; abort(); }
const char * ggml_type_name(enum ggml_type t) { (void)t; return "?"; }
size_t ggml_type_size(enum ggml_type t) { (void)t; abort(); }
"""


def build(llama, out):
    src = Path(llama) / "ggml"
    h = out.with_suffix(".c")
    h.write_text(HARNESS)
    subprocess.run(["gcc", "-O2", "-fPIC", "-shared", "-std=gnu11", f"-I{src}/include", f"-I{src}/src", str(h),
                    "-o", str(out), "-lm"], check=True)
    lib = ctypes.CDLL(str(out))
    for n in ("dequantize_row_iq4_xs", "dequantize_row_iq4_nl"):
        f = getattr(lib, n)
        f.restype = None
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    return lib


def ggml_dequant(lib, qtype, blocks):
    b = np.ascontiguousarray(blocks, dtype=np.uint8)
    *lead, rb = b.shape
    bpb, wpb = {"IQ4_XS": (136, 256), "IQ4_NL": (18, 32)}[qtype]
    k = rb // bpb * wpb
    rows = int(np.prod(lead))
    y = np.zeros(rows * k, np.float32)
    getattr(lib, f"dequantize_row_{qtype.lower()}")(b.ctypes.data, y.ctypes.data, rows * k)
    return y.reshape(*lead, k)


def main():
    llama = Path(sys.argv[1])
    sys.path.insert(0, str(llama / "gguf-py"))
    import gguf
    from alexct_quant import gguf_out, gptq, iq4
    from alexct_quant import iq4_ggml as g
    from tests_shared import correlated_x, weights  # noqa

    fails = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        lib = build(llama, td / "q.so")
        E, N, K, KD = 4, 64, 512, 256       # experts, ffn rows, hidden, ffn width (down input)
        # source GGUF
        src = td / "src.gguf"
        w = gguf.GGUFWriter(str(src), arch="qwen4exp")
        w.add_uint32("qwen4exp.block_count", 2)
        w.add_float32("qwen4exp.rope.freq_base", 1e7)
        w.add_array("tokenizer.ggml.tokens", ["a", "b", "c"])
        w.add_array("qwen4exp.ple_layer_ids", [2, 5])
        w.add_bool("x.flag", True)
        w.add_string("general.name", "tiny")
        rng = np.random.default_rng(0)
        other_f32 = rng.standard_normal((8, 16)).astype(np.float32)
        other_f16 = rng.standard_normal((3, 32)).astype(np.float16)
        w.add_tensor("token_embd.weight", other_f16)
        W = {}
        for name, n, k in (("blk.0.ffn_gate_exps.weight", N, K), ("blk.0.ffn_up_exps.weight", N, K),
                           ("blk.0.ffn_down_exps.weight", K, KD), ("blk.1.ffn_gate_up_exps.weight", 2 * N, K),
                           ("blk.1.ffn_down_exps.weight", K, KD)):
            W[name] = (torch.distributions.StudentT(4.0).sample((E, n, k)) * 0.02).float()
            if "gate_up" in name:          # source in Q8_0 to check a type change
                b = gguf.quants.quantize(W[name].numpy(), gguf.GGMLQuantizationType.Q8_0)
                w.add_tensor(name, b, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            else:
                q = g.quantize_iq4_xs(W[name].reshape(-1, k))
                w.add_tensor(name, g.pack_iq4_xs(q).numpy().reshape(E, n, -1), raw_dtype=gguf.GGMLQuantizationType.IQ4_XS)
        w.add_tensor("output.weight", other_f32)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

        # GPTQ results
        results = {}
        for qtype, chooser in (("IQ4_XS", iq4.make_chooser("ggml-xs", "xs")), ("IQ4_NL", iq4.make_chooser("ggml-nl", "fp16")),
                               ("IQ4_NL-own", iq4.make_chooser("own", "fp16"))):
            for name, Wt in W.items():
                k = Wt.shape[-1]
                acc = gptq.HessianAccumulator(E, k)
                for e in range(E):
                    acc.add_dense(e, correlated_x(1024, k, e))
                results[(qtype, name)] = gptq.gptq_quantize(Wt, acc.H, chooser)
        for qtype in ("IQ4_XS", "IQ4_NL", "IQ4_NL-own"):
            qt = qtype.split("-")[0]
            dst = td / f"out-{qtype}.gguf"
            rep = {name: gguf_out.Replacement(qt, (lambda r=results[(qtype, name)], qt=qt: gguf_out.ggml_blocks(r, qt)))
                   for name in W}
            gguf_out.write_gguf(src, dst, rep, {"alexct.quant": f"gptq {qtype}"}, progress=None)
            a, b = gguf.GGUFReader(str(src)), gguf.GGUFReader(str(dst))
            for f in a.fields.values():
                if f.name.startswith("GGUF."):
                    continue
                fb = b.fields[f.name]
                if f.contents() != fb.contents() or f.types != fb.types:
                    print("FAIL metadata", qtype, f.name); fails += 1
            if b.fields["alexct.quant"].contents() != f"gptq {qtype}":
                print("FAIL provenance key"); fails += 1
            if [t.name for t in a.tensors] != [t.name for t in b.tensors]:
                print("FAIL tensor order"); fails += 1
            for ta, tb in zip(a.tensors, b.tensors):
                if list(ta.shape) != list(tb.shape):
                    print("FAIL shape", ta.name, ta.shape, tb.shape); fails += 1
                if ta.name not in W:
                    if ta.tensor_type != tb.tensor_type or not np.array_equal(np.asarray(ta.data), np.asarray(tb.data)):
                        print("FAIL copy", ta.name); fails += 1
                    continue
                if tb.tensor_type.name != qt:
                    print("FAIL type", tb.name, tb.tensor_type); fails += 1
                ref = results[(qtype, ta.name)].dequant().numpy()
                got = ggml_dequant(lib, qt, np.asarray(tb.data))
                if not np.array_equal(got.reshape(ref.shape), ref):
                    print("FAIL dequant", qtype, ta.name, float(np.abs(got.reshape(ref.shape) - ref).max())); fails += 1
            print(f"{qtype}: {len(W)} expert tensors (separate + fused gate_up, IQ4_XS and Q8_0 sources) -> ggml "
                  f"dequantize == GPTQ dequant exactly; metadata, other tensors, order and shapes copied")
    print("ALL GGUF OUT TESTS PASSED" if not fails else f"{fails} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
