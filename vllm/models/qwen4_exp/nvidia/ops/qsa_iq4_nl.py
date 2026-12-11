# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T IQ4_NL codec for Qwen4 paged K and V."""

import torch
from vllm.triton_utils import tl, triton


IQ4_NL_PREFILL_SPLITS = 2
IQ4_NL_MAX_DECODE_SPLITS = 32


def iq4_nl_split_workspace_bytes(
    max_prefill_tokens: int, max_decode_tokens: int, num_heads: int, head_size: int
) -> int:
    """Upper bound for FP32 partial outputs and log-sum-exp values."""
    rows = max(
        IQ4_NL_PREFILL_SPLITS * max_prefill_tokens,
        IQ4_NL_MAX_DECODE_SPLITS * max_decode_tokens,
    )
    return rows * num_heads * (head_size + 1) * 4


@triton.jit
def _iq4_nl_level(code):
    # Map four codes per register with two 8-entry byte permutations.
    # The fourth bit of each code selects the corresponding table half.
    return tl.inline_asm_elementwise(
        asm="""
        {
          .reg .b32 even, odd, pairs, sel, lo, hi, upper;
          and.b32 even, $1, 0x00070007;
          shr.b32 odd, $1, 4;
          and.b32 odd, odd, 0x00700070;
          or.b32 pairs, even, odd;
          prmt.b32 sel, pairs, 0, 0x4420;
          prmt.b32 lo, 0xbfad9881, 0xf6eaddcf, sel;
          prmt.b32 hi, 0x26190d01, 0x71594535, sel;
          shl.b32 upper, $1, 4;
          prmt.b32 upper, upper, upper, 0xba98;
          lop3.b32 $0, lo, hi, upper, 0xd8;
        }
        """,
        constraints="=r,r",
        args=[code.to(tl.uint8)],
        dtype=tl.int8,
        is_pure=True,
        pack=4,
    )


@triton.jit
def load_iq4_nl(rows, dim, valid):
    """Expand a GGML-order group into registers using its own FP16 scale."""
    group = rows + (dim // 32) * 18
    packed = tl.load(group + 2 + dim % 16, valid, other=0).to(tl.int32)
    code = (packed >> ((dim // 16 % 2) * 4)) & 15
    # IQ4_NL groups and cache strides are even, so the scale is aligned.
    scale = tl.load(group.to(tl.pointer_type(tl.float16)), valid, other=0)
    return _iq4_nl_level(code).to(tl.float32) * scale.to(tl.float32)


@triton.jit
def quantize_iq4_query(query, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    q = query.to(tl.float32).reshape(BLOCK_M, HEAD_DIM // 32, 32).permute(1, 0, 2)
    amax = tl.max(tl.abs(q), axis=2)
    scale = tl.where(amax > 0.0, amax * (1.0 / 127.0), 1.0)
    q = tl.extra.cuda.libdevice.rint(q / scale[:, :, None])
    return tl.clamp(q, -127.0, 127.0).to(tl.int8), scale


@triton.jit
def score_iq4_int8(query, query_scale, rows, valid, HEAD_DIM: tl.constexpr):
    groups = tl.arange(0, HEAD_DIM // 32)
    dim = tl.arange(0, 32)
    starts = rows[None, :] + groups[:, None] * 18
    scale = tl.load(starts.to(tl.pointer_type(tl.float16)), valid[None, :], other=0)
    packed = tl.load(
        starts[:, None, :] + 2 + dim[None, :, None] % 16, valid[None, None, :], other=0
    )
    code = (packed.to(tl.int32) >> (4 * (dim[None, :, None] // 16))) & 15
    keys = _iq4_nl_level(code)
    dots = tl.dot(query, keys, out_dtype=tl.int32).to(tl.float32)
    return tl.sum(
        dots * (query_scale[:, :, None] * scale[:, None, :].to(tl.float32)), axis=0
    )


@triton.jit
def _iq4_nl_code(normalized):
    upper = normalized >= -4.5
    quarter = normalized >= tl.where(upper, 45.5, -57.0)
    pair_boundary = tl.where(
        upper, tl.where(quarter, 79.0, 19.0), tl.where(quarter, -28.5, -93.5)
    )
    pair = normalized >= pair_boundary
    final_boundary = tl.where(
        upper,
        tl.where(
            quarter,
            tl.where(pair, 101.0, 61.0),
            tl.where(pair, 31.5, 7.0),
        ),
        tl.where(
            quarter,
            tl.where(pair, -16.0, -42.0),
            tl.where(pair, -74.0, -115.5),
        ),
    )
    return (
        (upper.to(tl.int32) << 3)
        | (quarter.to(tl.int32) << 2)
        | (pair.to(tl.int32) << 1)
        | (normalized >= final_boundary).to(tl.int32)
    )


@triton.jit(do_not_specialize=["num_pages"])
def _store_iq4_nl(
    cache,
    slots,
    rows,
    stride_block,
    stride_token,
    stride_head,
    stride_row,
    stride_row_head,
    stride_row_dim,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + token).to(tl.int64)
    page = slot // PAGE_SIZE
    if slot < 0 or page >= num_pages:
        return

    dim = tl.arange(0, HEAD_DIM)
    values = tl.load(
        rows
        + token.to(tl.int64) * stride_row
        + head * stride_row_head
        + dim * stride_row_dim
    ).to(tl.float32)
    values = tl.where(tl.abs(values) < float("inf"), values, 0.0)
    groups = values.reshape(HEAD_DIM // 32, 32)
    index = tl.argmax(tl.abs(groups), axis=1, tie_break_left=True)
    signed_max = tl.sum(
        tl.where(tl.arange(0, 32)[None, :] == index[:, None], groups, 0.0), axis=1
    )
    # Keep the weighted fit dimensionless so extreme input cannot overflow it.
    active = tl.abs(signed_max) >= 1.0e-15
    initial_scale = tl.where(active, signed_max * (-1.0 / 127.0), 1.0)
    normalized = groups / initial_scale[:, None]
    codes = _iq4_nl_code(normalized)
    levels = _iq4_nl_level(codes).to(tl.float32)
    product = normalized * levels
    energy = tl.sum(product * product, axis=1)
    cross = tl.sum(product * normalized * normalized, axis=1)
    fitted = initial_scale * (cross / tl.where(energy > 0.0, energy, 1.0))
    scale = tl.where(active, tl.clamp(fitted, -65504.0, 65504.0), 0.0)
    bits = scale.to(tl.float16).to(tl.uint16, bitcast=True)

    dst = (
        cache
        + page * stride_block
        + (slot % PAGE_SIZE) * stride_token
        + head * stride_head
    )
    start = tl.arange(0, HEAD_DIM // 32) * 18
    tl.store(dst + start, (bits & 255).to(tl.uint8))
    tl.store(dst + start + 1, (bits >> 8).to(tl.uint8))
    codes = codes.reshape(HEAD_DIM // 32, 2, 16).permute(0, 2, 1)
    low, high = tl.split(codes)
    packed = tl.where(active[:, None], low | (high << 4), 0)
    tl.store(dst + start[:, None] + 2 + tl.arange(0, 16)[None, :], packed.to(tl.uint8))


def qsa_store_iq4_nl_cache(
    cache: torch.Tensor, slot_mapping: torch.Tensor, rows: torch.Tensor
) -> None:
    """Quantize post-RoPE K or V directly into the requested paged slots."""
    if not slot_mapping.numel():
        return
    _store_iq4_nl[(slot_mapping.numel(), rows.shape[1])](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        rows.stride(0),
        rows.stride(1),
        rows.stride(2),
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        HEAD_DIM=rows.shape[-1],
        num_warps=4,
    )
