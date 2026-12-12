# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time the FLA gated-delta-rule fwd_h kernel per config at a real chunk size.

Model agnostic: give the GDN head layout of any model (per TP rank).
Each config runs in a fresh process with VLLM_FLA_FWD_H_CONFIG pinned, so
the autotuner cannot substitute its T=64 warmup pick.

    python benchmarks/kernels/bench_lab_fla_fwd_h.py --tokens 4096 --seqs 1 \
        --heads 16 --key-heads 8 --head-dim 128
Pin the winner with VLLM_FLA_FWD_H_CONFIG=BV,warps,stages when serving.
"""

import argparse
import json
import os
import subprocess
import sys

CONFIGS = [
    (16, 4, 2), (16, 8, 2), (32, 2, 2), (32, 4, 2), (32, 4, 3), (32, 8, 2),
    (64, 4, 2), (64, 4, 3),
]  # fmt: skip


def run_one(args) -> None:
    import torch
    from triton.testing import do_bench

    from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
    )

    torch.manual_seed(0)
    n, t = args.seqs, args.tokens
    H, Hg, K = args.heads, args.key_heads, args.head_dim
    dev = "cuda"
    k = torch.randn(1, n * t, Hg, K, device=dev, dtype=torch.bfloat16) * 0.1
    w = torch.randn(1, n * t, H, K, device=dev, dtype=torch.bfloat16) * 0.1
    u = torch.randn(1, n * t, H, K, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(1, n * t, H, device=dev).cumsum(1) * 0.01
    cu = torch.arange(0, n + 1, device=dev, dtype=torch.int32) * t
    h0 = torch.randn(n, H, K, K, device=dev)

    def fn():
        chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu,
        )

    fn()
    ms = do_bench(fn, warmup=25, rep=200)
    print(json.dumps({"config": os.environ["VLLM_FLA_FWD_H_CONFIG"], "ms": ms}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--seqs", type=int, default=1)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--key-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--child", action="store_true")
    args = p.parse_args()
    if args.child:
        run_one(args)
        return
    results = []
    for bv, warps, stages in CONFIGS:
        env = dict(os.environ, VLLM_FLA_FWD_H_CONFIG=f"{bv},{warps},{stages}")
        r = subprocess.run(
            [sys.executable, __file__, "--child", *sys.argv[1:]],
            env=env,
            capture_output=True,
            text=True,
        )
        line = (r.stdout.strip().splitlines() or ["{}"])[-1]
        try:
            res = json.loads(line)
        except json.JSONDecodeError:
            res = {"config": f"{bv},{warps},{stages}", "error": r.stderr[-200:]}
        results.append(res)
        print(res, flush=True)
    ok = [r for r in results if "ms" in r]
    if ok:
        best = min(ok, key=lambda r: r["ms"])
        print(f"best: VLLM_FLA_FWD_H_CONFIG={best['config']} ({best['ms']:.3f} ms)")


if __name__ == "__main__":
    main()
