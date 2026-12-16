# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T IQ4_NL codec for paged K/V caches (model agnostic).

One head row holds HEAD_DIM // 32 groups of 32 values, each a 4-bit IQ4_NL
codebook index plus one fp16 scale per group. Any attention kernel that reads
K/V by row pointer can use the readers here; today Qwen4 QSA does.

Row layouts (both HEAD_DIM // 32 * 18 bytes, so page accounting is the same):
- GGML (default): per group `[fp16 scale][16 B codes]`, groups back to back.
  Byte j of a group holds dim j (low nibble) and dim 16 + j (high nibble).
- Planar (`VLLM_IQ4_NL_KV_PLANAR=1`): `[G x fp16 scales][G x 16 B codes]`.
  Same code bytes, but every group's codes start on a 16-byte boundary when
  G = 8 (HEAD_DIM 256), so a group loads as one 128-bit load instead of a
  byte/short gather. The cache content is a different format: writer and
  readers switch together; do not mix it with caches written by a process
  running the other layout (offloaded / persisted KV).

Readers:
- v1 (default): `score_iq4_int8` (each code byte loaded twice, nibble shift
  per element) and `load_iq4_nl` (V dequantized per element to bf16).
- v2 (`VLLM_IQ4_NL_KV_V2=1`, implied by planar): each code byte is loaded
  once and decoded to both levels in one PRMT pass; the query is loaded in the
  matching interleaved dim order; the V group scale is folded into the
  probabilities (bf16) instead of dequantizing V, and PV accumulates per group.
  `VLLM_IQ4_NL_KV_V2=k` / `=v` enable only the K or the V half.

`VLLM_IQ4_NL_KV_FUSED_STORE=1` quantizes K and V in one writer launch.
`VLLM_IQ4_NL_KV_SEARCH=7` makes the writer search group scales as llama.cpp's
IQ4_NL quantizer does (same format; only the write gets slower).
"""

import os

import torch

from vllm.triton_utils import tl, triton

_CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _env(name: str) -> str:
    return os.environ.get(name, "").strip().lower()


IQ4_NL_KV_PLANAR = _env("VLLM_IQ4_NL_KV_PLANAR") in ("1", "true", "on")
_V2 = _env("VLLM_IQ4_NL_KV_V2")
IQ4_NL_KV_V2_K = IQ4_NL_KV_PLANAR or _V2 in ("1", "true", "on", "k")
IQ4_NL_KV_V2_V = IQ4_NL_KV_PLANAR or _V2 in ("1", "true", "on", "v")
IQ4_NL_KV_FUSED_STORE = _env("VLLM_IQ4_NL_KV_FUSED_STORE") in ("1", "true", "on")
# QK dot for IQ4_NL keys: "imma" (int8 tensor-core tl.dot, default) or "dp4a"
# (CUDA-core dp4a over LUT-decoded words, as in the llama.cpp Pascal tile
# kernel). PV is unchanged.
IQ4_NL_KV_DOT_DP4A = _env("VLLM_IQ4_NL_KV_DOT") == "dp4a"
# Writer scale search width (llama.cpp IQ4_NL uses 7); 0 keeps the one-shot fit.
IQ4_NL_KV_SEARCH = int(_env("VLLM_IQ4_NL_KV_SEARCH") or 0)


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
def _iq4_nl_level_pair(byte):
    # One packed byte holds two codes. pack=4: four bytes per register give
    # eight levels, returned as (low-nibble levels, high-nibble levels). Each
    # half is the _iq4_nl_level LUT applied to (byte & 15) and (byte >> 4).
    return tl.inline_asm_elementwise(
        asm="""
        {
          .reg .b32 c, even, odd, pairs, sel, lo, hi, upper;
          and.b32 c, $2, 0x0f0f0f0f;
          and.b32 even, c, 0x00070007;
          shr.b32 odd, c, 4;
          and.b32 odd, odd, 0x00700070;
          or.b32 pairs, even, odd;
          prmt.b32 sel, pairs, 0, 0x4420;
          prmt.b32 lo, 0xbfad9881, 0xf6eaddcf, sel;
          prmt.b32 hi, 0x26190d01, 0x71594535, sel;
          shl.b32 upper, c, 4;
          prmt.b32 upper, upper, upper, 0xba98;
          lop3.b32 $0, lo, hi, upper, 0xd8;
          shr.b32 c, $2, 4;
          and.b32 c, c, 0x0f0f0f0f;
          and.b32 even, c, 0x00070007;
          shr.b32 odd, c, 4;
          and.b32 odd, odd, 0x00700070;
          or.b32 pairs, even, odd;
          prmt.b32 sel, pairs, 0, 0x4420;
          prmt.b32 lo, 0xbfad9881, 0xf6eaddcf, sel;
          prmt.b32 hi, 0x26190d01, 0x71594535, sel;
          shl.b32 upper, c, 4;
          prmt.b32 upper, upper, upper, 0xba98;
          lop3.b32 $1, lo, hi, upper, 0xd8;
        }
        """,
        constraints="=r,=r,r",
        args=[byte.to(tl.uint8)],
        dtype=(tl.int8, tl.int8),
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
def iq4_nl_v2_query_dims(dim):
    """Query dim to load at position `dim` for the v2 K reader: inside each
    group of 32, position 2j + s holds dim 16s + j (the order in which one
    code byte decodes to its two levels)."""
    return (dim // 32) * 32 + (dim % 2) * 16 + (dim % 32) // 2


@triton.jit
def _group_ptrs(rows, groups, j, HEAD_DIM: tl.constexpr, PLANAR: tl.constexpr):
    """(scale pointers, code-byte pointers) for broadcastable rows/groups/j."""
    if PLANAR:
        scale = rows.to(tl.pointer_type(tl.float16)) + groups
        codes = rows + (HEAD_DIM // 32) * 2 + groups * 16 + j
    else:
        start = rows + groups * 18
        scale = start.to(tl.pointer_type(tl.float16))
        codes = start + 2 + j
    return scale, codes


@triton.jit
def score_iq4_int8_v2(
    query, query_scale, rows, valid, HEAD_DIM: tl.constexpr, PLANAR: tl.constexpr
):
    """Int8 QK over IQ4_NL keys; `query` must be loaded with
    iq4_nl_v2_query_dims order. Returns fp32 scores (BLOCK_M, BLOCK_N)."""
    G: tl.constexpr = HEAD_DIM // 32
    groups = tl.arange(0, G)
    j = tl.arange(0, 16)
    scale_ptr, _ = _group_ptrs(
        rows[None, :], groups[:, None], 0, HEAD_DIM=HEAD_DIM, PLANAR=PLANAR
    )
    _, code_ptr = _group_ptrs(
        rows[None, None, :],
        groups[:, None, None],
        j[None, :, None],
        HEAD_DIM=HEAD_DIM,
        PLANAR=PLANAR,
    )
    scale = tl.load(scale_ptr, valid[None, :], other=0)
    packed = tl.load(code_ptr, valid[None, None, :], other=0)
    lo, hi = _iq4_nl_level_pair(packed)  # (G, 16, N) each
    keys = tl.join(lo, hi).permute(0, 1, 3, 2).reshape(G, 32, lo.shape[2])
    dots = tl.dot(query, keys, out_dtype=tl.int32).to(tl.float32)
    return tl.sum(
        dots * (query_scale[:, :, None] * scale[:, None, :].to(tl.float32)), axis=0
    )


@triton.jit
def _dp4a(a, b, acc, EMULATE: tl.constexpr):
    """Add the four signed byte products of int32 words a and b to acc."""
    if EMULATE:
        for s in tl.static_range(4):
            acc += ((a << (24 - 8 * s)) >> 24) * ((b << (24 - 8 * s)) >> 24)
        return acc
    return tl.inline_asm_elementwise(
        asm="dp4a.s32.s32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[a, b, acc],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _iq4_nl_level_emulated(code):
    level = tl.zeros_like(code) - 127
    level = tl.where(code == 1, -104, level)
    level = tl.where(code == 2, -83, level)
    level = tl.where(code == 3, -65, level)
    level = tl.where(code == 4, -49, level)
    level = tl.where(code == 5, -35, level)
    level = tl.where(code == 6, -22, level)
    level = tl.where(code == 7, -10, level)
    level = tl.where(code == 8, 1, level)
    level = tl.where(code == 9, 13, level)
    level = tl.where(code == 10, 25, level)
    level = tl.where(code == 11, 38, level)
    level = tl.where(code == 12, 53, level)
    level = tl.where(code == 13, 69, level)
    level = tl.where(code == 14, 89, level)
    return tl.where(code == 15, 113, level)


@triton.jit
def _iq4_nl_level_any(code, EMULATE: tl.constexpr):
    if EMULATE:
        return _iq4_nl_level_emulated(code)
    return _iq4_nl_level(code)


@triton.jit
def _iq4_nl_word_levels(word, EMULATE: tl.constexpr):
    """Four code bytes in one int32 -> (low-nibble levels, high-nibble levels),
    each four int8 levels packed in an int32 in the same byte order."""
    if EMULATE:
        lo = tl.zeros_like(word)
        hi = tl.zeros_like(word)
        for s in tl.static_range(4):
            byte = (word >> (8 * s)) & 255
            lo |= (_iq4_nl_level_emulated(byte & 15) & 255) << (8 * s)
            hi |= (_iq4_nl_level_emulated(byte >> 4) & 255) << (8 * s)
        return lo, hi
    return tl.inline_asm_elementwise(
        asm="""
        {
          .reg .b32 c, even, odd, pairs, sel, lo, hi, upper;
          and.b32 c, $2, 0x0f0f0f0f;
          and.b32 even, c, 0x00070007;
          shr.b32 odd, c, 4;
          and.b32 odd, odd, 0x00700070;
          or.b32 pairs, even, odd;
          prmt.b32 sel, pairs, 0, 0x4420;
          prmt.b32 lo, 0xbfad9881, 0xf6eaddcf, sel;
          prmt.b32 hi, 0x26190d01, 0x71594535, sel;
          shl.b32 upper, c, 4;
          prmt.b32 upper, upper, upper, 0xba98;
          lop3.b32 $0, lo, hi, upper, 0xd8;
          shr.b32 c, $2, 4;
          and.b32 c, c, 0x0f0f0f0f;
          and.b32 even, c, 0x00070007;
          shr.b32 odd, c, 4;
          and.b32 odd, odd, 0x00700070;
          or.b32 pairs, even, odd;
          prmt.b32 sel, pairs, 0, 0x4420;
          prmt.b32 lo, 0xbfad9881, 0xf6eaddcf, sel;
          prmt.b32 hi, 0x26190d01, 0x71594535, sel;
          shl.b32 upper, c, 4;
          prmt.b32 upper, upper, upper, 0xba98;
          lop3.b32 $1, lo, hi, upper, 0xd8;
        }
        """,
        constraints="=r,=r,r",
        args=[word],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _bit_or(a, b):
    return a | b


@triton.jit
def _pack_words(bytes_, ROWS: tl.constexpr, WORDS: tl.constexpr):
    """(ROWS, 4 * WORDS) values in [0, 255] -> (ROWS, WORDS) little-endian int32."""
    shifts = tl.arange(0, 4) * 8
    b = tl.reshape(bytes_.to(tl.int32), (ROWS, WORDS, 4)) << shifts[None, None, :]
    return tl.reduce(b, 2, _bit_or)


@triton.jit
def score_iq4_dp4a(
    q_rows,
    q_valid,
    rows,
    valid,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PLANAR: tl.constexpr,
    EMULATE: tl.constexpr = False,
):
    """IQ4_NL QK on CUDA cores: fp32 scores (BLOCK_M, BLOCK_N) for query rows
    `q_rows` (natural dim order, any float dtype) against the key rows `rows`.

    Per 32-dim group the query is quantized to int8 (absmax / 127, as in the
    tensor-core path), packed four dims per int32, and dotted with dp4a
    against the key code words decoded by one PRMT LUT pass per word, so each
    code byte is loaded and decoded once.
    """
    d = tl.arange(0, 32)
    j = tl.arange(0, 16)
    scores = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for g in tl.static_range(HEAD_DIM // 32):
        q = tl.load(
            q_rows[:, None] + 32 * g + d[None, :], mask=q_valid[:, None], other=0.0
        ).to(tl.float32)
        amax = tl.max(tl.abs(q), axis=1)
        q_scale = tl.where(amax > 0.0, amax * (1.0 / 127.0), 1.0)
        q = q / q_scale[:, None]
        if EMULATE:  # noqa: SIM108 (constexpr); round half to even, as rint
            q = (q + 12582912.0) - 12582912.0
        else:
            q = tl.extra.cuda.libdevice.rint(q)
        q = tl.clamp(q, -127.0, 127.0)
        q_words = _pack_words(q.to(tl.int32) & 255, BLOCK_M, 8)
        # Word w of a code group holds dims 4w..4w+3 (low nibbles) and
        # 16+4w..16+4w+3 (high nibbles): pair them with query words w and 4+w.
        q_lo, q_hi = tl.split(tl.permute(tl.reshape(q_words, (BLOCK_M, 2, 4)), 0, 2, 1))
        scale_ptr, _ = _group_ptrs(rows, g, 0, HEAD_DIM=HEAD_DIM, PLANAR=PLANAR)
        _, code_ptr = _group_ptrs(
            rows[:, None], g, j[None, :], HEAD_DIM=HEAD_DIM, PLANAR=PLANAR
        )
        k_scale = tl.load(scale_ptr, valid, other=0)
        codes = tl.load(code_ptr, valid[:, None], other=0)
        k_lo, k_hi = _iq4_nl_word_levels(_pack_words(codes, BLOCK_N, 4), EMULATE)
        acc = tl.zeros((BLOCK_M, BLOCK_N, 4), dtype=tl.int32)
        acc = _dp4a(q_lo[:, None, :], k_lo[None, :, :], acc, EMULATE)
        acc = _dp4a(q_hi[:, None, :], k_hi[None, :, :], acc, EMULATE)
        dots = tl.sum(acc, axis=2).to(tl.float32)
        scores += dots * (q_scale[:, None] * k_scale.to(tl.float32)[None, :])
    return scores


@triton.jit
def pv_iq4_v2(
    acc3, probabilities, rows, valid, HEAD_DIM: tl.constexpr, PLANAR: tl.constexpr
):
    """acc3 (G, BLOCK_M, 32) fp32 += P @ V per group, with V = level * scale.

    The per-(token, group) scale is folded into P (one bf16 rounding, like the
    v1 path's bf16 P) so V stays exact bf16 integer levels. The caller rescales acc3
    by alpha first and reads (BLOCK_M, HEAD_DIM) as
    acc3.permute(1, 0, 2).reshape(BLOCK_M, HEAD_DIM).
    """
    G: tl.constexpr = HEAD_DIM // 32
    groups = tl.arange(0, G)
    j = tl.arange(0, 16)
    scale_ptr, _ = _group_ptrs(
        rows[:, None], groups[None, :], 0, HEAD_DIM=HEAD_DIM, PLANAR=PLANAR
    )
    _, code_ptr = _group_ptrs(
        rows[:, None, None],
        groups[None, :, None],
        j[None, None, :],
        HEAD_DIM=HEAD_DIM,
        PLANAR=PLANAR,
    )
    vscale = tl.load(scale_ptr, valid[:, None], other=0)  # (N, G)
    packed = tl.load(code_ptr, valid[:, None, None], other=0)  # (N, G, 16)
    lo, hi = _iq4_nl_level_pair(packed)
    # Natural dim order inside the group: 16s + j.
    lev = tl.join(lo, hi).permute(0, 1, 3, 2).reshape(lo.shape[0], G, 32)
    lev = lev.permute(1, 0, 2).to(tl.bfloat16)  # (G, N, 32)
    pg = (
        probabilities[None, :, :] * vscale.to(tl.float32).permute(1, 0)[:, None, :]
    ).to(tl.bfloat16)  # (G, M, N)
    return tl.dot(pg, lev, acc=acc3)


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
    cache_v,
    slots,
    rows,
    rows_v,
    stride_block,
    stride_token,
    stride_head,
    stride_row,
    stride_row_head,
    stride_row_dim,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PLANAR: tl.constexpr = False,
    PAIR: tl.constexpr = False,
    SEARCH: tl.constexpr = 0,
    EMULATE: tl.constexpr = False,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    if PAIR:  # noqa: SIM102 (constexpr guard)
        # Grid axis 2 picks K (0) or V (1): one launch writes both caches,
        # which must share strides (two views of the same page storage).
        if tl.program_id(2) == 1:
            cache = cache_v
            rows = rows_v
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
    # x^2-weighted least-squares scale for the codes; SEARCH > 0 also tries
    # 2 * SEARCH codings around the max-mapped one and keeps the best fit,
    # then re-picks the codes at that scale (llama.cpp's IQ4_NL ntry search).
    codes = _iq4_nl_code(normalized)
    levels = _iq4_nl_level_any(codes, EMULATE).to(tl.float32)
    product = normalized * levels
    energy = tl.sum(product * product, axis=1)
    cross = tl.sum(product * normalized * normalized, axis=1)
    if SEARCH > 0:
        for t in tl.static_range(2 * SEARCH + 1):
            shrink = (127.0 + SEARCH - t) / 127.0
            levels = _iq4_nl_code(normalized * shrink)
            product = normalized * _iq4_nl_level_any(levels, EMULATE).to(tl.float32)
            energy_t = tl.sum(product * product, axis=1)
            cross_t = tl.sum(product * normalized * normalized, axis=1)
            better = cross_t * cross_t * energy > cross * cross * energy_t
            energy = tl.where(better, energy_t, energy)
            cross = tl.where(better, cross_t, cross)
    fit = cross / tl.where(energy > 0.0, energy, 1.0)
    if SEARCH > 0:
        codes = _iq4_nl_code(normalized / tl.where(fit != 0.0, fit, 1.0)[:, None])
    fitted = initial_scale * fit
    scale = tl.where(active, tl.clamp(fitted, -65504.0, 65504.0), 0.0)
    bits = scale.to(tl.float16).to(tl.uint16, bitcast=True)

    dst = (
        cache
        + page * stride_block
        + (slot % PAGE_SIZE) * stride_token
        + head * stride_head
    )
    g = tl.arange(0, HEAD_DIM // 32)
    codes = codes.reshape(HEAD_DIM // 32, 2, 16).permute(0, 2, 1)
    low, high = tl.split(codes)
    packed = tl.where(active[:, None], low | (high << 4), 0)
    if PLANAR:
        scale_start = g * 2
        code_start = (HEAD_DIM // 32) * 2 + g * 16
    else:
        scale_start = g * 18
        code_start = g * 18 + 2
    tl.store(dst + scale_start, (bits & 255).to(tl.uint8))
    tl.store(dst + scale_start + 1, (bits >> 8).to(tl.uint8))
    tl.store(dst + code_start[:, None] + tl.arange(0, 16)[None, :], packed.to(tl.uint8))


def store_iq4_nl_kv_cache(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
    *,
    planar: bool | None = None,
) -> None:
    """Quantize K or V rows `[tokens, heads, HEAD_DIM]` into paged slots of a
    `[pages, page_size, heads, row_bytes]` uint8 cache view."""
    if not slot_mapping.numel():
        return
    _store_iq4_nl[(slot_mapping.numel(), rows.shape[1])](
        cache,
        cache,
        slot_mapping,
        rows,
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
        PLANAR=IQ4_NL_KV_PLANAR if planar is None else planar,
        SEARCH=IQ4_NL_KV_SEARCH,
        num_warps=4,
    )


def store_iq4_nl_kv_pair(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    planar: bool | None = None,
) -> None:
    """Write K and V; with VLLM_IQ4_NL_KV_FUSED_STORE=1 in one launch (grid
    axis 2) when both caches and both row tensors share shapes and strides."""
    if not slot_mapping.numel():
        return
    if (
        not IQ4_NL_KV_FUSED_STORE
        or keys.dtype != values.dtype
        or key_cache.stride() != value_cache.stride()
        or key_cache.shape != value_cache.shape
        or keys.stride() != values.stride()
        or keys.shape != values.shape
    ):
        store_iq4_nl_kv_cache(key_cache, slot_mapping, keys, planar=planar)
        store_iq4_nl_kv_cache(value_cache, slot_mapping, values, planar=planar)
        return
    _store_iq4_nl[(slot_mapping.numel(), keys.shape[1], 2)](
        key_cache,
        value_cache,
        slot_mapping,
        keys,
        values,
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        keys.stride(0),
        keys.stride(1),
        keys.stride(2),
        key_cache.shape[0],
        PAGE_SIZE=key_cache.shape[1],
        HEAD_DIM=keys.shape[-1],
        PLANAR=IQ4_NL_KV_PLANAR if planar is None else planar,
        PAIR=True,
        SEARCH=IQ4_NL_KV_SEARCH,
        num_warps=4,
    )


def unpack_iq4_nl_rows(packed: torch.Tensor, planar: bool = False) -> torch.Tensor:
    """Reference decode of `[..., row_bytes]` uint8 rows to bf16 (tests)."""
    codebook = torch.tensor(_CODEBOOK, dtype=torch.float32, device=packed.device)
    groups_n = packed.shape[-1] // 18
    if planar:
        scale = packed[..., : 2 * groups_n].contiguous().view(torch.float16).float()
        payload = packed[..., 2 * groups_n :].unflatten(-1, (groups_n, 16)).long()
        scale = scale[..., None]
    else:
        groups = packed.unflatten(-1, (groups_n, 18))
        scale = groups[..., :2].contiguous().view(torch.float16).float()
        payload = groups[..., 2:].long()
    codes = torch.cat((payload & 15, payload >> 4), dim=-1)
    return (codebook[codes] * scale).flatten(-2).to(torch.bfloat16)
