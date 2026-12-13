#!/usr/bin/env python3
"""xdev_identity.py (Alex_C.T lab, 2026-12-13): does the Qwen4 GPTQ quantizer give bit-identical output on every device?

  make SNAPDIR             build helper A's tiny random Qwen4 snapshot + calibration tokens once (copy it to other boxes)
  run SNAPDIR DEVICE OUT   calibrate it on DEVICE (cpu | cuda:N) for gptq-ggml-xs/xs and gptq-own/bf16, print SHA-256 of
                           every cached layer tensor (codes, scales, headers) as JSON lines to OUT
  diff A.json B.json       compare two runs tensor by tensor (and count differing codes)
"""
import hashlib
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def make(snapdir):
    import numpy as np
    import torch
    import test_qwen4_gptq as t
    snapdir = Path(snapdir)
    (snapdir / "snap").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tc = t.tiny_config()
    t.make_snapshot(snapdir / "snap", tc)
    rng = np.random.default_rng(1)
    toks = rng.integers(2, tc.vocab_size, size=32 * 128)
    toks[rng.integers(0, toks.size, 20)] = 1
    np.save(snapdir / "tokens.npy", toks)
    print("snapshot written", snapdir)


def run(snapdir, device, out):
    import torch
    from safetensors import safe_open
    import test_qwen4_gptq as t
    snapdir = Path(snapdir)
    rows = []
    for quantizer, fmt in (("gptq-ggml-xs", "xs"), ("gptq-own", "bf16")):
        cache = snapdir / f"cache-{device.replace(':', '')}-{quantizer}"
        t.run(snapdir / "snap", cache, snapdir / "tokens.npy", quantizer=quantizer, format=fmt, device=device, gptq_blocksize=256,
              min_expert_tokens=8)
        for f in sorted(cache.glob("layer_*.safetensors")):
            with safe_open(f, framework="pt") as st:
                for k in sorted(st.keys()):
                    v = st.get_tensor(k).contiguous()
                    rows.append({"q": quantizer, "file": f.name, "tensor": k,
                                 "sha": hashlib.sha256(v.view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()})
    Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"{device}: {len(rows)} tensors hashed -> {out}")


def diff(a, b):
    A = {(r["q"], r["file"], r["tensor"]): r["sha"] for r in map(json.loads, Path(a).read_text().splitlines())}
    B = {(r["q"], r["file"], r["tensor"]): r["sha"] for r in map(json.loads, Path(b).read_text().splitlines())}
    same = sum(1 for k in A if B.get(k) == A[k])
    print(f"{a} vs {b}: {same}/{len(A)} tensors identical")
    for k in sorted(A):
        if B.get(k) != A[k]:
            print("  differs:", k)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"make": lambda: make(sys.argv[2]), "run": lambda: run(sys.argv[2], sys.argv[3], sys.argv[4]),
     "diff": lambda: diff(sys.argv[2], sys.argv[3])}[cmd]()
