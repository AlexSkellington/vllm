# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 QSA sparse attention kernel time for IQ4_NL / FP8 / BF16 KV caches.

One layer, one TP rank (default: 8 query heads on 1 KV head, head dim 256, as
Qwen4-35B-A3B at TP2). The IQ4_NL codec flags are read at import, so compare
QK dot modes with separate runs:

    python benchmarks/kernels/bench_qsa_kv_decode.py --kv iq4
    VLLM_IQ4_NL_KV_DOT=dp4a python benchmarks/kernels/bench_qsa_kv_decode.py --kv iq4
    python benchmarks/kernels/bench_qsa_kv_decode.py --kv fp8 --prefill-rows 4096
    python benchmarks/kernels/bench_qsa_kv_decode.py --kv fp8 --sweep-prefill

--sweep-prefill times each prefill (BLOCK_N, splits, warps) in --prefill-configs;
the winner goes in VLLM_ALEXCT_QSA_PREFILL_CONFIG.
"""

import argparse

import torch

from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.triton_utils import triton
from vllm.v1.attention.ops.iq4_nl_kv import IQ4_NL_KV_DOT_DP4A, store_iq4_nl_kv_pair


def build(args, rows: int):
    torch.manual_seed(0)
    dev = "cuda"
    page, kv_heads, hd = 16, args.kv_heads, args.head_dim
    pages_per_req = triton.cdiv(args.context, page)
    reqs = max(1, rows // args.rows_per_req)
    num_pages = pages_per_req * reqs
    if args.kv == "iq4":
        row = hd // 32 * 18
        storage = torch.zeros(num_pages, kv_heads, page, 2 * row, dtype=torch.uint8)
        storage = storage.to(dev)
        k_cache, v_cache = storage.transpose(1, 2).split(row, dim=-1)
        slots = torch.arange(num_pages * page, device=dev)
        kv = torch.randn(num_pages * page, kv_heads, hd, device=dev).bfloat16()
        store_iq4_nl_kv_pair(k_cache, v_cache, slots, kv, kv.roll(1, 0))
    else:
        shape = (num_pages, page, kv_heads, hd)
        k_cache = torch.randn(shape, device=dev).bfloat16()
        v_cache = torch.randn(shape, device=dev).bfloat16()
        if args.kv == "fp8":
            k_cache = k_cache.to(torch.float8_e4m3fn)
            v_cache = v_cache.to(torch.float8_e4m3fn)
            if torch.cuda.get_device_capability() < (8, 9):
                k_cache, v_cache = k_cache.view(torch.uint8), v_cache.view(torch.uint8)
    table = torch.arange(num_pages, device=dev, dtype=torch.int32).view(reqs, -1)
    block_topk = args.topk_tokens // args.compress
    visible = args.context // args.compress
    ids = torch.stack(
        [torch.randperm(visible, device=dev)[:block_topk] for _ in range(rows)]
    ).to(torch.int32)
    positions = torch.full((rows,), args.context - 1, device=dev, dtype=torch.int64)
    requests = (torch.arange(rows, device=dev) // args.rows_per_req).to(torch.int32)
    q = torch.randn(rows, args.q_heads, hd, device=dev).bfloat16()
    if args.kv == "fp8":
        q = q.to(torch.float8_e4m3fn)
    gate = torch.randn(rows, args.q_heads, hd, device=dev).bfloat16()
    return q, k_cache, v_cache, ids, table, requests, gate, positions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kv", choices=["iq4", "fp8", "bf16"], default="iq4")
    p.add_argument("--q-heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=1)
    p.add_argument("--head-dim", type=int, default=256)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--topk-tokens", type=int, default=2048)
    p.add_argument("--compress", type=int, default=8)
    p.add_argument("--rows-per-req", type=int, default=3, help="1 + MTP drafts")
    p.add_argument("--decode-rows", type=int, nargs="*", default=[1, 3, 6])
    p.add_argument("--prefill-rows", type=int, nargs="*", default=[512, 4096])
    p.add_argument("--sweep-prefill", action="store_true")
    p.add_argument(
        "--prefill-configs",
        nargs="*",
        default=[
            f"{n},{s},{w}"
            for n in (16, 32, 64, 128)
            for s in (1, 2)
            for w in (1, 2, 4, 8)
        ],
        help="BLOCK_N,SPLITS,WARPS",
    )
    args = p.parse_args()
    dot = "dp4a" if IQ4_NL_KV_DOT_DP4A else "imma"
    runs = [(False, rows, None) for rows in args.decode_rows]
    configs = args.prefill_configs if args.sweep_prefill else [None]
    runs += [(True, rows, cfg) for rows in args.prefill_rows for cfg in configs]
    for prefill, rows, cfg in runs:
        if cfg:
            qsa_ops._PREFILL_CONFIG_OVERRIDE = tuple(int(v) for v in cfg.split(","))
        q, kc, vc, ids, table, reqs, gate, pos = build(args, rows)
        kw = dict(output_gate=gate, positions=pos, compress_ratio=args.compress)
        if args.kv == "iq4":
            kw["iq4_nl"] = True
        elif args.kv == "fp8":
            kw.update(k_scale=1.0, v_scale=1.0)

        def fn(q=q, kc=kc, vc=vc, ids=ids, t=table, r=reqs, kw=kw, pf=prefill):
            qsa_ops.qsa_sparse_paged_attention(q, kc, vc, ids, t, r, pf, **kw)

        try:
            fn()
            ms = triton.testing.do_bench_cudagraph(fn, rep=200)
        except Exception as e:  # e.g. out of shared memory
            print(f"prefill rows={rows} cfg={cfg} failed: {type(e).__name__}")
            continue
        print(
            f"kv={args.kv} dot={dot if args.kv == 'iq4' else '-'} "
            f"{'prefill' if prefill else 'decode'} rows={rows} "
            f"{'cfg=' + cfg + ' ' if cfg else ''}"
            f"{ms * 1e3:.1f} us  {rows / ms * 1e3:.0f} rows/s"
        )


if __name__ == "__main__":
    main()
