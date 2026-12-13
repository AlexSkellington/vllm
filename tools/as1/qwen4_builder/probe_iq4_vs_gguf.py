#!/usr/bin/env python3
"""probe_iq4_vs_gguf.py (AS1 host, 2026-12-12, Alex_C.T): per layer, imatrix-weighted reconstruction error of
(a) our IQ4_NL g32 quantizer (qwen4_iq4nl_ct.make_iq4nl_quantizer) and (b) the llama.cpp GGUF IQ4_XS tensors decoded
exactly in fp32 (d * (ls - 32) * level, no bf16 rounding) and (c) the same GGUF codes with bf16-rounded scales (what
the vLLM import serves). Same BF16 source, same imatrix weights (in_sum2 / count).
usage: probe_iq4_vs_gguf.py LAYER [LAYER...] [--experts N]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

LAB = Path("/var/lib/as1-qwen4-lab")
sys.path.insert(0, str(LAB))
import qwen4_routed_ct_native as base  # noqa: E402
import qwen4_iq4nl_ct as nl  # noqa: E402
from gguf import GGUFReader  # noqa: E402
from safetensors import safe_open  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("layers", type=int, nargs="+")
p.add_argument("--experts", type=int, default=8)
p.add_argument("--threads", type=int, default=16)
a = p.parse_args()
torch.set_num_threads(a.threads)
snap = LAB / "bf16-c93e56b8"
idx = __import__("json").loads((snap / base.INDEX).read_bytes())["weight_map"]
reader = GGUFReader(str(LAB / "gguf/Qwen4-35B-A3B-Pascal-IQ4_XS-allint-rf32-mtpdv64k.gguf"))
T = {t.name: t for t in reader.tensors}
grid = torch.tensor(nl.KV_IQ4NL, dtype=torch.float32)
quant = nl.make_iq4nl_quantizer(torch, 7, 2)
NAMES = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}


def gguf_decode(layer, proj, e, n, k):
    t = T[f"blk.{layer}.{NAMES[proj]}.weight"]
    rows = np.asarray(t.data).reshape(-1, k // 256 * 136)[e * n:(e + 1) * n]
    b = rows.reshape(n, -1, 136)
    d = np.ascontiguousarray(b[..., :2]).view("<f2")[..., 0].astype(np.float32)
    sh = np.ascontiguousarray(b[..., 2:4]).view("<u2")[..., 0]
    g = np.arange(8)
    ls = ((b[..., 4:8][..., g // 2] >> (4 * (g % 2))) & 15) | (((sh[..., None] >> (2 * g)) & 3) << 4)
    sc = torch.from_numpy((d[..., None] * (ls.astype(np.int16) - 32)).reshape(n, -1).astype(np.float32))
    nib = b[..., 8:].reshape(n, -1, 16)
    ix = torch.from_numpy(np.concatenate((nib & 15, nib >> 4), axis=-1).reshape(n, k).astype(np.int64))
    return ix, sc


with base.calibration(LAB / "imatrix-Qwen4-35B-A3B.gguf") as stats:
    for layer in a.layers:
        tot = {"own_iq4nl": 0.0, "gguf_fp32": 0.0, "gguf_bf16": 0.0}
        for kind in ("gate_up_proj", "down_proj"):
            name = f"model.language_model.layers.{layer}.mlp.experts.{kind}"
            spec = base.RoutedTensor(layer, kind)
            with safe_open(snap / idx[name], framework="pt", device="cpu") as f:
                tensor = f.get_tensor(name)
            for e in range(a.experts):
                for proj in spec.projections:
                    m = spec.split(tensor[e], proj).float()
                    n, k = m.shape
                    vals = stats.importance(layer, proj, e, k)
                    imp = torch.ones(k) if vals is None else torch.tensor(vals, dtype=torch.float32)
                    c, s = quant(m, 4, 32, imp)
                    own = nl.dequant_iq4nl(torch, c, s)
                    ix, sc = gguf_decode(layer, proj, e, n, k)
                    lv = grid[ix].view(n, k // 32, 32)
                    g32 = (lv * sc.view(n, -1, 1)).view(n, k)
                    g16 = (lv * sc.to(torch.bfloat16).float().view(n, -1, 1)).view(n, k)
                    for key, w in (("own_iq4nl", own), ("gguf_fp32", g32), ("gguf_bf16", g16)):
                        tot[key] += float((((w - m) ** 2) * imp).sum())
        print(f"layer {layer} ({'W5-sensitive' if layer in base.W5 else 'ordinary'}), {a.experts} experts: "
              + ", ".join(f"{key} {v:.4g}" for key, v in tot.items())
              + f" | own/gguf_fp32 {tot['own_iq4nl'] / tot['gguf_fp32']:.3f}, gguf_bf16/gguf_fp32 {tot['gguf_bf16'] / tot['gguf_fp32']:.4f}",
              flush=True)
