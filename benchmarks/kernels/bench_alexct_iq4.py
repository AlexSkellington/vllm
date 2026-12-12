# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare IQ4 codebook kernels with BF16, token INT8 and group-32 INT8 inputs."""

import argparse
import json
from functools import partial

import torch
from bench_alexct_sm86 import timing
from humming.forward import humming_forward
from humming.schema.humming import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors

from vllm.utils import _lab_humming_cache


def run(n, k, rows, rotate_mb=48):
    _lab_humming_cache.install()
    torch.manual_seed(2026)
    dtype = torch.bfloat16
    schema = HummingWeightSchema(b_dtype="iq4nl", weight_scale_group_size=32)
    packed = {
        "weight": torch.randint(
            -(2**31), 2**31, (n, k // 8), device="cuda", dtype=torch.int32
        ),
        "weight_scale": torch.randn((n, k // 32), device="cuda", dtype=dtype) / 64,
    }
    inputs = (
        ("bf16", HummingInputSchema()),
        ("int8_token", HummingInputSchema(a_dtype="int8")),
        ("int8_group32", HummingInputSchema(a_dtype="int8", input_scale_group_size=32)),
    )
    arms = {}
    for name, input_schema in inputs:
        if not input_schema.is_compatible_with(schema, dtype):
            raise ValueError(f"Unsupported IQ4 benchmarking mode {name}")
        config, tensors = prepare_and_transform_humming_tensors(
            packed, n, k, schema, input_schema, torch_dtype=dtype, device="cuda:0"
        )
        locks = torch.zeros(2048, dtype=torch.int32, device="cuda")
        weights = [v for v in tensors.values() if isinstance(v, torch.Tensor)]
        size = sum(v.numel() * v.element_size() for v in weights)
        copies = min(16, max(1, -(-rotate_mb * 2**20 // size)))
        clones = [
            {key: getattr(v, "clone", lambda v=v: v)() for key, v in tensors.items()}
            for _ in range(copies - 1)
        ]
        arms[name] = [
            partial(humming_forward, config, **c, locks=locks)
            for c in [tensors, *clones]
        ]
    for m in rows:
        x = torch.randn((m, k), device="cuda", dtype=dtype)
        output = torch.empty((m, n), device="cuda", dtype=dtype)
        control = arms["bf16"][0](x).float()
        calls = [[partial(f, x, outputs=output) for f in fs] for fs in arms.values()]
        errors = []
        for call in calls:
            candidate = call[0]().float()
            errors.append(((candidate - control).norm() / control.norm()).item())
        for name, error, time in zip(arms, errors, timing(calls), strict=True):
            print(
                json.dumps(dict(n=n, k=k, m=m, mode=name, rms=error, us=time)),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=3072)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[1, 2, 4, 8, 16, 512, 1600, 4096]
    )
    parser.add_argument("--rotate-mb", type=int, default=48)
    args = parser.parse_args()
    run(args.n, args.k, args.rows, args.rotate_mb)
