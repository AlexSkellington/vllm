# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure CuTe-DSL skinny GEMM plans against cuBLAS on this GPU.

vLLM routes unquantized BF16 linears with a listed `(N, K)` local weight shape
through the skinny GEMM at the token counts of its plan (router gates, GDN
in_proj_ba, small gates). Built-in plans exist only for a few GPUs. This sweep
times F.linear and every valid skinny config for each `--shapes N,K` at each
`--tokens` count under CUDA graph replay, with enough weight copies to keep
them out of L2, and writes the configs that beat cuBLAS by `--min-gain` to a
JSON file that VLLM_LAB_SKINNY_GEMM_PLANS loads at startup.

Example (per-rank shapes of the served model; MTP 2 decodes 3 and 6 tokens):
  python benchmarks/kernels/bench_lab_skinny_gemm.py \\
      --shapes 256,2048 32,2048 1,2048 --tokens 1 2 3 4 6 8 \\
      --output /tmp/skinny_sm86.json
  VLLM_LAB_SKINNY_GEMM_PLANS=/tmp/skinny_sm86.json vllm serve ...
"""

import argparse
import itertools
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    shape_dynamic_skinny_gemm,
)


def candidates(m: int, n: int, k: int):
    for block, outputs, unroll, width in itertools.product(
        (64, 128, 256), (1, 2), (1, 2, 4), (4, 8)
    ):
        if n % outputs or k % (block * width) or k < block * width * unroll:
            continue
        yield SkinnyGemmConfig(m, block, outputs, unroll, width, static_k=k)


def time_graph(fn, weights, x, repeats: int) -> float:
    """Microseconds per call, cycling through weight copies in one graph."""
    fn(x, weights[0])
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for w in weights:
            fn(x, w)
    graph.replay()
    start, end = torch.Event(enable_timing=True), torch.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return 1e3 * start.elapsed_time(end) / (repeats * len(weights))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", required=True, help="N,K per rank")
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 2, 3, 4, 6, 8])
    parser.add_argument("--min-gain", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--l2-flush-mb", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert shape_dynamic_skinny_gemm.is_available(), "needs the cutlass DSL"
    capability = torch.cuda.get_device_capability()
    plans = []
    for shape in args.shapes:
        n, k = map(int, shape.split(","))
        copies = max(1, args.l2_flush_mb * 2**20 // (n * k * 2))
        weights = [
            torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / k**0.5
            for _ in range(min(copies, 256))
        ]
        tokens = {}
        for m in args.tokens:
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            ref = F.linear(x, weights[0])
            base = time_graph(F.linear, weights, x, args.repeats)
            best = None
            for config in candidates(m, n, k):
                try:
                    out = shape_dynamic_skinny_gemm(x, weights[0], config)
                    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
                    us = time_graph(
                        lambda a, b, c=config: shape_dynamic_skinny_gemm(a, b, c),
                        weights,
                        x,
                        args.repeats,
                    )
                except (AssertionError, RuntimeError, ValueError) as error:
                    print(f"  N={n} K={k} M={m} {config}: {error}".splitlines()[0])
                    continue
                if best is None or us < best[0]:
                    best = (us, config)
            line = f"N={n:6d} K={k:6d} M={m:2d} cuBLAS {base:7.2f} us"
            if best is not None:
                gain = 1 - best[0] / base
                line += f" | skinny {best[0]:7.2f} us ({gain:+.1%}) {best[1]}"
                if gain >= args.min_gain:
                    config = best[1]
                    tokens[str(m)] = {
                        name: getattr(config, name)
                        for name in SkinnyGemmConfig.__dataclass_fields__
                    }
            print(line, flush=True)
        if tokens:
            plans.append({"n": n, "k": k, "tokens": tokens})
        del weights
        torch.accelerator.empty_cache()
    table = {"version": 1, "capability": list(capability), "plans": plans}
    args.output.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote plans for {len(plans)} shapes to {args.output}")


if __name__ == "__main__":
    main()
