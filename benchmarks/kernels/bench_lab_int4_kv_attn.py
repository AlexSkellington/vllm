# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time INT4 per-token-head KV decode attention per VLLM_INT4_KV_ATTN_DOT mode.

Model agnostic: give any GQA layout (per TP rank). Each mode runs in a fresh
process because the mode is read at import.

    python benchmarks/kernels/bench_lab_int4_kv_attn.py --rows 1 4 \
        --length 32768 131072 --q-heads 16 --kv-heads 2 --head-dim 256
"""

import argparse
import functools
import json
import os
import subprocess
import sys

MODES = ("tf32", "half", "int8")


def run_one(args) -> None:
    import torch
    from triton.testing import do_bench

    from vllm.v1.attention.ops.int4_per_token_head import (
        INT4_KV_ATTN_DOT,
        unified_attention_int4,
    )

    torch.manual_seed(0)
    dev, bs, hd = "cuda", 16, args.head_dim
    hq, hk, segs = args.q_heads, args.kv_heads, 16
    for rows in args.rows:
        for length in args.length:
            blocks = rows * (length // bs + 1)
            kc = torch.randint(0, 256, (blocks, bs, hk, hd // 2), device=dev)
            kc = kc.to(torch.uint8)
            vc = torch.randint_like(kc, 0, 256)
            ks = torch.rand(blocks, bs, hk, device=dev) * 0.05 + 0.01
            vs = torch.rand_like(ks) * 0.05 + 0.01
            q = torch.randn(rows, hq, hd, device=dev, dtype=torch.bfloat16)
            out = torch.empty_like(q)
            table = torch.randperm(blocks, device=dev, dtype=torch.int32)
            table = table.view(rows, -1)
            seq = torch.full((rows,), length, device=dev, dtype=torch.int32)
            cu = torch.arange(rows + 1, device=dev, dtype=torch.int32)
            pad = 1 << (hd - 1).bit_length()
            seg_out = torch.empty(rows, hq, segs, pad, device=dev)
            seg_max = torch.empty(rows, hq, segs, device=dev)
            seg_sum = torch.empty(rows, hq, segs, device=dev)

            fn = functools.partial(
                unified_attention_int4,
                q,
                kc,
                vc,
                out,
                cu_seqlens_q=cu,
                max_seqlen_q=1,
                seqused_k=seq,
                max_seqlen_k=length,
                softmax_scale=hd**-0.5,
                window_size=(-1, -1),
                block_table=table,
                softcap=0,
                sinks=None,
                alibi_slopes=None,
                use_alibi_sqrt=False,
                qq_bias=None,
                output_scale=None,
                mm_prefix_range=None,
                k_scale_cache=ks,
                v_scale_cache=vs,
                seq_threshold_3D=rows,
                num_par_softmax_segments=segs,
                softmax_segm_output=seg_out,
                softmax_segm_max=seg_max,
                softmax_segm_expsum=seg_sum,
            )
            ms = do_bench(fn, warmup=25, rep=200)
            print(json.dumps(dict(mode=INT4_KV_ATTN_DOT, rows=rows, len=length, ms=ms)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, nargs="+", default=[1, 4])
    p.add_argument("--length", type=int, nargs="+", default=[32768, 131072])
    p.add_argument("--q-heads", type=int, default=16)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=256)
    p.add_argument("--child", action="store_true")
    args = p.parse_args()
    if args.child:
        run_one(args)
        return
    for mode in MODES:
        env = {**os.environ, "VLLM_INT4_KV_ATTN_DOT": mode}
        cmd = [sys.executable, __file__, "--child", *sys.argv[1:]]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        for line in res.stdout.splitlines():
            if line.startswith("{"):
                r = json.loads(line)
                print(f"{mode:5s} rows={r['rows']} len={r['len']}: {r['ms']:.3f} ms")
        if res.returncode:
            print(mode, "failed:", res.stderr[-500:])


if __name__ == "__main__":
    main()
