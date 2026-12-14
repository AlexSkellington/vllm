#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# AlexCT: offline error sweep for the INT8 all-reduce settings.
# Credit: Alex_C.T
"""Compare INT8 all-reduce settings on real or synthetic TP2 partial sums.

numpy only (no torch, no GPU): a bit-faithful twin of the Triton kernels in
vllm/distributed/device_communicators/alexct_int8_allreduce.py (fp32 math,
fma emulated in float64, bf16 output rounded to nearest even).

Real data: run the server once with
    ALEXCT_AR_INT8=1 ALEXCT_AR_INT8_DUMP=/tmp/ardump
on a normal prompt (it syncs the stream, so not for speed runs). Each rank keeps
its partial sum of every 7th INT8 all-reduce in a ring of 8 files; rank 0 and
rank 1 slot k are the same all-reduce. Then:
    python tools/as1/alexct_ar_int8_sweep.py --dump /tmp/ardump
Without --dump it uses synthetic heavy-tailed partial sums (outlier channels,
sink tokens), which only show the shape of the trade-off.

Columns, per setting, over all tensors: B/elem on the wire (bf16 = 2.0),
rel RMS error ||e|| / ||sum||, then the per-token relative error
||e_t|| / ||sum_t|| as mean, p99.9 and max. The token tail columns are the
proxy for the worst-token KL; the mean is the proxy for mean KLD. 'nccl-bf16'
is the plain bf16 all-reduce (one bf16 rounding of the exact sum).
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

F32 = np.float32
INV127 = F32(1.0 / 127.0)

DEFAULT_SETTINGS = [
    "m1-g16-fp16",  # landed default (lab v2)
    "m1-g8-fp16",
    "m0-g16-fp32",
    "m0-g8-fp32",
    "m2-g16-fp16",
    "m1-g32-fp16",
    "m0-g16-fp16",
]


def parse_setting(name: str) -> tuple[int, int, str]:
    m, g, s = name.split("-")
    return int(m[1:]), int(g[1:]), s


def to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=F32).view(np.uint32)
    u = (u + (((u >> 16) & 1) + 0x7FFF)) & 0xFFFF0000
    return u.astype(np.uint32).view(F32)


def quantize(x: np.ndarray, mode: int, group: int, scale: str):
    y = x.reshape(-1, group).astype(F32)
    if mode == 1:
        y = (np.sign(y) * np.sqrt(np.abs(y))).astype(F32)
    elif mode == 2:
        a = np.abs(y)
        c = np.where(
            a > 0, np.exp(np.log(np.maximum(a, F32(1e-30))) * F32(1.0 / 3.0)), 0
        ).astype(F32)
        y = np.where(y < 0, -c, c).astype(F32)
    s = np.abs(y).max(axis=1)
    s = s.astype(np.float16).astype(F32) if scale == "fp16" else s.astype(F32)
    with np.errstate(divide="ignore"):
        inv = np.where(s > 0, F32(127.0) / s, F32(0)).astype(F32)
    q = (y * inv[:, None]).astype(F32)
    q = np.trunc(np.where(q >= 0, q + F32(0.5), q - F32(0.5)))
    return np.clip(q, -127, 127).astype(np.int8), s


def dequant_sum(parts, mode: int) -> np.ndarray:
    acc = None
    for q, s in parts:
        v = (q.astype(F32) * (s * INV127)[:, None]).astype(F32)
        if acc is None:
            acc = np.zeros_like(v)
        if mode == 0:
            acc = (acc + v).astype(F32)
        elif mode == 1:
            acc = (v.astype(np.float64) * np.abs(v) + acc).astype(F32)
        else:
            vv = (v * v).astype(F32)
            acc = (vv.astype(np.float64) * v + acc).astype(F32)
    return to_bf16(acc.reshape(-1))


def int8_all_reduce(xs, mode: int, group: int, scale: str) -> np.ndarray:
    return dequant_sum([quantize(x.reshape(-1), mode, group, scale) for x in xs], mode)


def load_dump(path: str, hidden: int | None):
    pairs = []
    for f0 in sorted(glob.glob(os.path.join(path, "ar_r0_s*.npy"))):
        f1 = f0.replace("ar_r0_", "ar_r1_")
        if not os.path.exists(f1):
            continue
        with open(f0[:-4] + ".json") as m0, open(f1[:-4] + ".json") as m1:
            meta0, meta1 = json.load(m0), json.load(m1)
        if meta0["call"] != meta1["call"]:
            print(f"skip {f0}: ranks dumped different calls")
            continue
        a, b = np.load(f0), np.load(f1)
        h = hidden or a.shape[-1]
        pairs.append((f"call{meta0['call']}", a.reshape(-1, h), b.reshape(-1, h)))
    return pairs


def synthetic(tokens: int, hidden: int, seed: int):
    rng = np.random.default_rng(seed)
    chan = np.exp(rng.normal(0, 0.5, hidden)).astype(F32)
    massive = rng.choice(hidden, 4, replace=False)
    pairs = []
    for k in range(4):
        xs = []
        for _ in range(2):
            x = rng.standard_t(4, (tokens, hidden)).astype(F32) * chan
            x[:, massive] *= rng.uniform(30, 200, len(massive)).astype(F32)
            x[::97] *= 20  # sink-like tokens with large norms
            xs.append(to_bf16(x.reshape(-1)).reshape(tokens, hidden))
        pairs.append((f"synthetic{k}", xs[0], xs[1]))
    return pairs


def token_errors(out: np.ndarray, exact: np.ndarray) -> np.ndarray:
    e = out.astype(np.float64).reshape(exact.shape) - exact
    num = np.sqrt((e * e).sum(axis=1))
    den = np.sqrt((exact * exact).sum(axis=1)) + 1e-30
    return num / den


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", help="ALEXCT_AR_INT8_DUMP directory")
    ap.add_argument("--hidden", type=int, help="token width (default: last dim)")
    ap.add_argument(
        "--settings",
        nargs="*",
        default=DEFAULT_SETTINGS,
        help="m<mode>-g<group>-<fp16|fp32>, e.g. m1-g16-fp16",
    )
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--synthetic-hidden", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.dump:
        pairs = load_dump(args.dump, args.hidden)
        if not pairs:
            raise SystemExit(f"no rank-0/rank-1 pairs in {args.dump}")
    else:
        pairs = synthetic(args.tokens, args.synthetic_hidden, args.seed)
    print(
        f"{len(pairs)} tensors, {sum(a.size for _, a, _ in pairs)} elements per rank"
        f"{'' if args.dump else ' (synthetic)'}"
    )

    rows = []
    for name in ["nccl-bf16"] + list(args.settings):
        tok, sq_e, sq_ref = [], 0.0, 0.0
        for _, a, b in pairs:
            exact = a.astype(np.float64) + b
            if name == "nccl-bf16":
                out = to_bf16((a + b).astype(F32).reshape(-1))
                bpe = 2.0
            else:
                mode, group, scale = parse_setting(name)
                out = int8_all_reduce([a, b], mode, group, scale)
                bpe = 1.0 + (2 if scale == "fp16" else 4) / group
            e = out.astype(np.float64) - exact.reshape(-1)
            sq_e += float((e * e).sum())
            sq_ref += float((exact * exact).sum())
            tok.append(token_errors(out, exact))
        t = np.concatenate(tok)
        rows.append(
            (
                name,
                bpe,
                np.sqrt(sq_e / sq_ref),
                t.mean(),
                np.quantile(t, 0.999),
                t.max(),
            )
        )

    print(
        f"{'setting':<14}{'B/elem':>8}{'relRMS':>11}{'tok mean':>11}"
        f"{'tok p99.9':>11}{'tok max':>11}"
    )
    for name, bpe, rms, mean, p999, mx in rows:
        print(f"{name:<14}{bpe:>8.3f}{rms:>11.3e}{mean:>11.3e}{p999:>11.3e}{mx:>11.3e}")


if __name__ == "__main__":
    main()
