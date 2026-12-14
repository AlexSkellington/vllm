#!/usr/bin/env python3
"""xdev_identity.py (Alex_C.T lab, 2026-12-13; Claude Duet 2026-12-14): do the GPTQ quantizers give bit-identical
output on every device, streamed or resident, on one GPU or several?

  make SNAPDIR             build Duet's tiny random snapshots once (copy SNAPDIR to other boxes): Qwen4, and Qwen3.5
                           dense + MoE with their source GGUFs (the Qwen3.8 / Qwen3.6 shapes, for alexct_gptq.py)
  run SNAPDIR SETUP OUT    calibrate them with SETUP, print SHA-256 of every cached layer tensor (codes, scales,
                           headers) and of the final hidden state as JSON lines to OUT. SETUP:
                             cpu | cuda:0               one device, weights resident on it
                             cuda:0+stream              low-VRAM mode (hidden state, experts, finished Hessians and,
                                                        during each dense solve, the rest of the layer in pinned
                                                        CPU memory)
                             cuda:0+cap6                --max-gpu-gb 6 (streams if the estimate is above 6 GiB)
                             cuda:0,cuda:1              expert batches split over two same-model GPUs (+stream works)
                           Mixed GPU models are refused (cuda:0,cuda:1 on a 3090 + P5000 box raises).
  diff A.json B.json       compare two runs tensor by tensor

Same GPU model: cuda:0 = cuda:0+stream = cuda:0,cuda:1 = cuda:0,cuda:1+stream, every tensor (the contract of
alexct_quant/runtime.py: only where weights wait changes, never which device or which batch computes what)."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "alexct_gptq"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def make(snapdir):
    import numpy as np
    import torch
    import test_alexct_gptq as g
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
    for tag, moe in (("dense", False), ("moe", True)):
        m = g.make_model(g.tiny_config(moe), seed=3 if moe else 4)
        g.save_snapshot(m, snapdir / f"q35-{tag}")
        g.write_source_gguf(snapdir / f"q35-{tag}.gguf", "qwen35moe" if moe else "qwen35",
                            g.convert(m, merged=not moe, fused=moe))
    np.save(snapdir / "q35-tokens.npy", np.random.default_rng(7).integers(0, 512, size=32 * 64))
    print("snapshots written", snapdir)


def _setup(setup):
    devs, *opts = setup.split("+")
    kw = {"devices": devs, "device": devs.split(",")[0], "stream": None, "max_gpu_gb": None}
    for o in opts:
        if o == "stream":
            kw["stream"] = True
        elif o.startswith("cap"):
            kw["max_gpu_gb"] = float(o[3:])
        else:
            raise SystemExit(f"unknown option +{o}")
    return kw


def _sha(v):
    import torch
    return hashlib.sha256(v.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def run(snapdir, setup, out):
    from safetensors import safe_open
    import test_alexct_gptq as g
    import test_qwen4_gptq as t
    snapdir = Path(snapdir)
    kw = _setup(setup)
    tag = setup.replace(":", "").replace(",", "_").replace("+", "-")
    jobs = []
    for quantizer, fmt in (("gptq-ggml-xs", "xs"), ("gptq-own", "bf16")):
        jobs.append(("qwen4", quantizer, snapdir / f"cache-{tag}-{quantizer}", lambda c, q=quantizer, f=fmt: t.run(
            snapdir / "snap", c, snapdir / "tokens.npy", quantizer=q, format=f, gptq_blocksize=256,
            min_expert_tokens=8, **kw)))
    for m in ("dense", "moe"):
        jobs.append((f"q35-{m}", "gptq-ggml-xs", snapdir / f"cache-{tag}-q35-{m}", lambda c, m=m: g.run(
            snapdir / f"q35-{m}", snapdir / f"q35-{m}.gguf", c, snapdir / "q35-tokens.npy", **kw)))
    rows = []
    for model, quantizer, cache, fn in jobs:
        h = fn(cache)
        peaks = {f.stem: json.loads(f.read_text()).get("peak_gpu_gib") for f in sorted(cache.glob("layer_*.json"))}
        print(f"{setup} {model} {quantizer}: peak GPU GiB per layer {peaks}")
        rows.append({"m": model, "q": quantizer, "file": "final", "tensor": "h", "sha": _sha(h)})
        for f in sorted(cache.glob("layer_*.safetensors")):
            with safe_open(f, framework="pt") as st:
                for k in sorted(st.keys()):
                    rows.append({"m": model, "q": quantizer, "file": f.name, "tensor": k,
                                 "sha": _sha(st.get_tensor(k))})
    Path(out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"{setup}: {len(rows)} tensors hashed -> {out}")


def diff(a, b):
    def load(p):
        return {(r.get("m", "qwen4"), r["q"], r["file"], r["tensor"]): r["sha"]
                for r in map(json.loads, Path(p).read_text().splitlines())}
    A, B = load(a), load(b)
    same = sum(1 for k in A if B.get(k) == A[k])
    print(f"{a} vs {b}: {same}/{len(A)} tensors identical")
    for k in sorted(A):
        if B.get(k) != A[k]:
            print("  differs:", k)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"make": lambda: make(sys.argv[2]), "run": lambda: run(sys.argv[2], sys.argv[3], sys.argv[4]),
     "diff": lambda: diff(sys.argv[2], sys.argv[3])}[cmd]()
