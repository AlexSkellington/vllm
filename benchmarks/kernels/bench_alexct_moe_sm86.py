# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Screen Humming indexed-MoE schedules on SM86 at Qwen4 decode shapes.

The lab SM86 overrides in vllm/utils/_lab_humming_sm86.py only retune dense
projections, so routed experts run on stock Humming picks. This sweep times the
two expert GEMMs (w13: N=2*moe_inter, K=hidden, top_k routed rows per token;
w2: N=hidden, K=moe_inter, one row per routed pair) for a few decode token
counts, checks every candidate against the stock schedule's output, and reports
microseconds and weight GB/s. With --write-table it writes the winners that beat
stock by --min-gain into a table that _lab_humming_sm86 applies when
VLLM_ALEXCT_SM86_MOE_TABLE points at it.

Routing rotates through --routings different expert sets inside the timed CUDA
graph, so weights are not served from L2 between replays.

Example (stop production first; ~10-20 min with compiles):
  python benchmarks/kernels/bench_alexct_moe_sm86.py \\
      --weights iq4nl:32 uint4:32 uint5:32 uint8:32 --activations int8 \\
      --tokens 1 2 4 8 --output /tmp/moe_sweep.jsonl \\
      --write-table /tmp/alexct_sm86_moe.json

Pass --tp-size to sweep the per-rank expert shapes the server runs, and put
the decode token counts of the server in --tokens (with N speculative tokens a
step scores streams * (N + 1) tokens, e.g. 3 and 6 for MTP 2 at 1 and 2
streams). Entries match on exact shapes; the server logs any MoE GEMM the
table does not cover.
"""

import argparse
import json
import math
import statistics
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from humming import dtypes
from humming.config.config import ComputeConfig, LayerConfig
from humming.config.enum import WeightScaleType
from humming.forward import humming_forward, may_quant_input
from humming.kernel.humming import HummingKernel
from humming.schema import HummingWeightSchema
from humming.testing import runner as R
from humming.testing.data import generate_moe_tensors
from humming.tune import get_heuristics_config

from vllm.utils import _lab_humming_cache, _lab_humming_sm86

GEMM_TYPE = "indexed"


class _StorageRunner(R.KernelTestRunner):
    """Packs random weights; codebook dtypes reuse the UInt4 index layout."""

    def prepare_weight(self):
        cfg = self.layer_config
        if not getattr(cfg.b_dtype, "dtype_str", "").startswith("iq4nl"):
            return super().prepare_weight()
        torch.manual_seed(self.test_case.seed + 123)
        n, k, gs = cfg.shape_n, cfg.shape_k, cfg.weight_scale_group_size
        w = R.generate_random_tensor(
            (cfg.num_experts, n, k),
            dtype=cfg.param_dtype,
            std_scale=1.0,
            group_size=gs,
            device=self.device,
        )
        schema = HummingWeightSchema(
            b_dtype=dtypes.uint4,
            bs_dtype=cfg.bs_dtype,
            weight_scale_group_size=gs,
            weight_scale_type=cfg.weight_scale_type,
        )
        t = schema.quant_tensor(w, schema, cfg.param_dtype, allow_negative_scale=True)
        del w
        self.weight_ref = None
        self.layer_config, t = R.prepare_fp16_e8m0_scale(cfg, t)
        self.kernel_tensors = R.transform_humming_tensors(self.layer_config, t)


def timing(functions, repeats=16):
    graphs = []
    pool = torch.cuda.graph_pool_handle()
    for function in functions:
        function(0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            for i in range(repeats):
                function(i)
        graph.replay()
        graphs.append(graph)
    torch.accelerator.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = [[] for _ in graphs]
    for trial in range(10):
        order = range(len(graphs))
        for i in order if trial % 2 == 0 else reversed(order):
            start.record()
            graphs[i].replay()
            end.record()
            end.synchronize()
            samples[i].append(start.elapsed_time(end) * 1000 / repeats)
    return [statistics.median(values) for values in samples]


def candidates(base, n, k, sms, full=False):
    """Stock first, then block_n x warp_n x K warps x stages x stream-K
    (x CTAs/SM with --full).

    block_m stays the stock pick: vLLM aligns routed rows to it."""
    yield "stock", base
    block_m = base["block_shape"][0]
    warp_m = base["warp_shape"][0]
    warp_k = base["warp_shape"][2]
    base_stages = base.get("num_stages", 2)
    base_ctas = base.get("num_ctas_per_sm", 1)
    stage_options = (2, 3, 4) if full else sorted({base_stages, 4})
    cta_options = (1, 2) if full else (base_ctas,)
    seen = set()
    for block_n in (64, 128, 256):
        if n % block_n:
            continue
        for warp_n in (32, 64):
            if warp_n > block_n:
                continue
            warps_mn = (block_m // warp_m) * (block_n // warp_n)
            for k_warps in (1, 2, 4):
                if warps_mn * k_warps not in (4, 8):
                    continue
                block_k = warp_k * k_warps
                if k % block_k:
                    continue
                for stages in stage_options:
                    for stream_k in (False, True):
                        for ctas in cta_options:
                            tuning = base | {
                                "block_shape": (block_m, block_n, block_k),
                                "warp_shape": (warp_m, warp_n, warp_k),
                                "num_stages": stages,
                                "num_ctas_per_sm": ctas,
                                "use_stream_k": stream_k,
                                "num_sms": sms,
                            }
                            key = json.dumps(tuning, sort_keys=True, default=list)
                            if key in seen:
                                continue
                            seen.add(key)
                            name = (
                                f"n{block_n}-wn{warp_n}-k{block_k}-s{stages}"
                                f"-c{ctas}-sk{int(stream_k)}"
                            )
                            yield name, tuning


def build_layer(name, n, k, experts, weight, activation):
    b_name, group = weight.split(":")
    group = int(group)
    a_name, _, act_group = activation.partition(":")
    a_dtype = dtypes.DataType.from_str(a_name)
    act_group = int(act_group or 0)
    kwargs = dict(
        shape_n=n,
        shape_k=k,
        num_experts=experts,
        b_dtype=dtypes.DataType.from_str(b_name),
        a_dtype=a_dtype,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=group,
        weight_scale_type=WeightScaleType.GROUP,
        sm_version=86,
    )
    if a_dtype.num_bits < 16:
        kwargs["input_scale_group_size"] = act_group
    layer_config = LayerConfig(**kwargs)
    case = R.KernelTestCase(
        name=name,
        layer_config=layer_config,
        compute_config=ComputeConfig(gemm_type=GEMM_TYPE),
        top_k=1,
    )
    runner = _StorageRunner(case)
    return runner.layer_config, runner.kernel_tensors


def precompile(layer_config, configs):
    """Compile all candidates in parallel; on any invalid config, fall back to
    compiling lazily one by one (invalid ones then fail individually)."""
    specs = [[0, 1 << 30, config] for config in configs]
    try:
        HummingKernel.prepare_kernels(
            layer_config.to_str(),
            json.dumps({"gemm_type": GEMM_TYPE}),
            json.dumps(specs, default=list),
        )
    except Exception as error:  # noqa: BLE001
        first = str(error).splitlines()[0][:120] if str(error) else type(error).__name__
        print(f"  batch compile failed ({first}); compiling one by one", flush=True)


def routings(tokens, top_k, experts, count, device):
    """`count` routings of `tokens` tokens; each picks distinct experts, and
    consecutive routings use disjoint experts where the pool allows."""
    generator = torch.Generator().manual_seed(7)
    order = torch.randperm(experts, generator=generator)
    result = []
    offset = 0
    for _ in range(count):
        rows = []
        for _ in range(tokens):
            if offset + top_k > experts:
                order = torch.randperm(experts, generator=generator)
                offset = 0
            rows.append(order[offset : offset + top_k])
            offset += top_k
        result.append(torch.stack(rows).to(device=device, dtype=torch.int32))
    return result


def weight_bytes(layer_config, topk_ids):
    unique = int(torch.unique(topk_ids).numel())
    n, k = layer_config.shape_n, layer_config.shape_k
    bits = layer_config.b_dtype.num_bits
    groups = math.ceil(k / layer_config.weight_scale_group_size)
    return unique * (
        n * k * bits // 8 + n * groups * layer_config.bs_dtype.num_bits // 8
    )


def run_case(args, out, label, n, k, top_k, weight, activation, tokens_list, table):
    torch.manual_seed(141)
    layer_config, tensors = build_layer(label, n, k, args.experts, weight, activation)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    locks = torch.zeros(4096, dtype=torch.int32, device="cuda")
    tensor_args = {
        name: tensors[name]
        for name in ("weight", "weight_scale", "zero_point", "bias", "weight_scale_2")
        if name in tensors
    }
    apply = partial(humming_forward, layer_config, locks=locks, **tensor_args)
    key = _lab_humming_sm86.moe_table_key(layer_config, GEMM_TYPE)
    case = SimpleNamespace(
        label=label,
        n=n,
        k=k,
        top_k=top_k,
        weight=weight,
        activation=activation,
        layer_config=layer_config,
        apply=apply,
        key=key,
        sms=sms,
    )
    previous_m = 0
    for tokens in tokens_list:
        previous_m = run_tokens(args, out, case, tokens, previous_m, table)


def run_tokens(args, out, case, tokens, previous_m, table):
    """Time every candidate for one decode token count; returns routed rows."""
    label, n, k, top_k = case.label, case.n, case.k, case.top_k
    weight, activation = case.weight, case.activation
    layer_config, apply, key, sms = case.layer_config, case.apply, case.key, case.sms
    # vLLM passes valid_shape_m = routed pairs for both GEMMs. w13 reads
    # `tokens` rows and routes each to top_k experts; w2 reads one row per
    # pair (top_k=1), aligned by the same routing flattened to [pairs, 1].
    rows = tokens * args.top_k
    sets = routings(tokens, args.top_k, args.experts, args.routings, "cuda")
    if top_k == 1:
        sets = [ids.reshape(-1, 1) for ids in sets]
        in_rows = rows
    else:
        in_rows = tokens
    x = torch.randn((in_rows, k), dtype=torch.bfloat16, device="cuda") * 0.5
    if layer_config.a_dtype.num_bits < 16:
        q, scale = may_quant_input(layer_config, x)
    else:
        q, scale = x, None
    output = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
    base = get_heuristics_config(layer_config, shape_m=rows, gemm_type=GEMM_TYPE)
    aligned = {}

    def moe_args(block_m, i):
        if block_m not in aligned:
            aligned[block_m] = []
            for ids in sets:
                _, _, sorted_ids, expert_ids, num_tokens_padded = generate_moe_tensors(
                    ids,
                    args.experts,
                    gemm_type=GEMM_TYPE,
                    block_size_config=block_m,
                )
                aligned[block_m].append((sorted_ids, expert_ids, num_tokens_padded))
        sorted_ids, expert_ids, num_tokens_padded = aligned[block_m][i % len(sets)]
        return dict(
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            top_k=sets[0].shape[1],
            valid_shape_m=rows,
            compute_config={"gemm_type": GEMM_TYPE},
        )

    def call(config, i):
        return apply(
            q,
            input_scale=scale,
            outputs=output,
            tuning_config=config,
            **moe_args(config["block_shape"][0], i),
        )

    reference = None
    timed, records = [], []
    if args.stock_only:
        variants = [("stock", base)]
    else:
        variants = list(candidates(base, n, k, sms, args.full))
        precompile(layer_config, [config for _, config in variants])
    for name, config in variants:
        row = {
            "case": label,
            "weight": weight,
            "activation": activation,
            "tokens": tokens,
            "shape_m": rows,
            "n": n,
            "k": k,
            "schedule": name,
            "config": config,
        }
        records.append(row)
        try:
            result = call(config, 0).float().clone()
            if reference is None:
                reference = result
                row["relative_rms"] = 0.0
            else:
                err = (result - reference).norm() / reference.norm().clamp_min(1e-6)
                row["relative_rms"] = err.item()
            if row["relative_rms"] < 0.01:
                timed.append((row, partial(call, config)))
            else:
                row["error"] = "mismatch vs stock"
        except (AssertionError, RuntimeError, ValueError) as error:
            row["error"] = str(error).splitlines()[0][:200]
        if name == "stock" and "error" in row:
            break  # no reference to check or beat
    latencies = timing([function for _, function in timed]) if timed else []
    bytes_per_call = statistics.mean(weight_bytes(layer_config, ids) for ids in sets)
    for (row, _), latency in zip(timed, latencies, strict=True):
        row["microseconds"] = latency
        row["weight_gbps"] = bytes_per_call / latency / 1e3
    for row in records:
        print(json.dumps(row, default=list), file=out, flush=True)
    ok = [r for r in records if "microseconds" in r]
    stock = next((r for r in ok if r["schedule"] == "stock"), None)
    best = min(ok, key=lambda r: r["microseconds"]) if ok else None
    if stock and best:
        gain = 1 - best["microseconds"] / stock["microseconds"]
        print(
            f"{label:4s} {weight:9s} A{activation:7s} T={tokens:<3d} "
            f"stock {stock['microseconds']:7.1f} us {stock['weight_gbps']:6.0f} GB/s | "
            f"best {best['schedule']:28s} {best['microseconds']:7.1f} us "
            f"{best['weight_gbps']:6.0f} GB/s ({gain:+.1%})",
            flush=True,
        )
        if table is not None and best is not stock and gain >= args.min_gain:
            override = {
                name: best["config"][name]
                for name in _lab_humming_sm86._TUNING_KEYS
                if name in best["config"]
            }
            table["entries"].append(
                key
                | {
                    "min_shape_m": previous_m,
                    "max_shape_m": rows,
                    "override": override,
                    "measured": {
                        "stock_us": round(stock["microseconds"], 2),
                        "best_us": round(best["microseconds"], 2),
                    },
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--moe-inter", type=int, default=512)
    parser.add_argument(
        "--tp-size", type=int, default=1, help="splits --moe-inter across ranks"
    )
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument(
        "--weights",
        nargs="+",
        default=["iq4nl:32", "uint4:32", "uint5:32", "uint8:32"],
        help="dtype:weight_group",
    )
    parser.add_argument(
        "--activations",
        nargs="+",
        default=["int8"],
        help="int8 (per token), int8:32 (group), or bfloat16",
    )
    parser.add_argument("--layers", nargs="+", default=["w13", "w2"])
    parser.add_argument("--routings", type=int, default=16)
    parser.add_argument("--stock-only", action="store_true")
    parser.add_argument(
        "--full", action="store_true", help="also sweep stages 3 and CTAs/SM"
    )
    parser.add_argument("--min-gain", type=float, default=0.03)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write-table", type=Path)
    args = parser.parse_args()

    _lab_humming_cache.install()
    assert torch.cuda.get_device_capability() == (8, 6), "SM86 sweep"
    torch.set_float32_matmul_precision("highest")
    props = torch.cuda.get_device_properties(0)
    table = None
    if args.write_table:
        table = {
            "version": 1,
            "device": props.name,
            "sm_count": props.multi_processor_count,
            "entries": [],
        }
    assert args.moe_inter % args.tp_size == 0, "--moe-inter must split evenly"
    inter = args.moe_inter // args.tp_size
    shapes = {
        "w13": (2 * inter, args.hidden, args.top_k),
        "w2": (args.hidden, inter, 1),
    }
    with args.output.open("w") as out:
        for activation in args.activations:
            for weight in args.weights:
                for label in args.layers:
                    n, k, top_k = shapes[label]
                    try:
                        run_case(
                            args,
                            out,
                            label,
                            n,
                            k,
                            top_k,
                            weight,
                            activation,
                            args.tokens,
                            table,
                        )
                    except Exception as error:  # keep sweeping other dtypes
                        print(
                            f"{label} {weight} A{activation}: FAILED {error}",
                            flush=True,
                        )
                    torch.accelerator.empty_cache()
    if table is not None:
        args.write_table.write_text(json.dumps(table, indent=1, default=list) + "\n")
        print(f"wrote {len(table['entries'])} entries to {args.write_table}")


if __name__ == "__main__":
    main()
