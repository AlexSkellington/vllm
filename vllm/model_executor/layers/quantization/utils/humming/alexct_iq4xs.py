# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T compact IQ4_XS weight scales (4.25 bits per weight).

llama.cpp's IQ4_XS super-block covers 256 weights along K: an fp16 scale `d`,
eight 6-bit sub-scales `ls` and 128 bytes of IQ4_NL codes. The weight of group
`g` is `kvalues[code] * d * (ls[g] - 32)`, and that product is exact in fp32.

On the GPU the codes keep the Humming int32 packing of the `alexct_iq4nl`
path. The scales stay in one 8-byte header per super-block, which is the
GGUF block without its codes:

    bytes 0-1  d (fp16)        bytes 2-3  scales_h (2 high bits of each ls)
    bytes 4-7  scales_l (4 low bits of each ls, two groups per byte)

so a header is one aligned 64-bit load. Nothing here depends on a model.
"""

import torch

from vllm.triton_utils import tl, triton

ALEXCT_IQ4XS_BLOCK = 256
ALEXCT_IQ4XS_GROUP = 32
ALEXCT_IQ4XS_HEADER_BYTES = 8
ALEXCT_IQ4XS_GGUF_BLOCK_BYTES = 136
ALEXCT_IQ4NL_LEVELS = (-127, -104, -83, -65, -49, -35, -22, -10)
ALEXCT_IQ4NL_LEVELS += (1, 13, 25, 38, 53, 69, 89, 113)


def alexct_iq4xs_split_gguf(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split GGUF IQ4_XS rows (uint8 [N, K / 256 * 136]) into compact parts.

    Returns Humming-packed codes (int32 [N, K / 8], consecutive K in each
    nibble from bit 0) and headers (uint8 [N, K / 256, 8]).
    """
    if blocks.dtype != torch.uint8 or blocks.dim() != 2:
        raise ValueError("expected two-dimensional uint8 GGUF IQ4_XS rows")
    n = blocks.shape[0]
    blocks = blocks.view(n, -1, ALEXCT_IQ4XS_GGUF_BLOCK_BYTES)
    headers = blocks[..., :ALEXCT_IQ4XS_HEADER_BYTES].contiguous()
    # GGUF puts K index i and i + 16 of a group in one byte.
    nibbles = blocks[..., ALEXCT_IQ4XS_HEADER_BYTES:].reshape(n, -1, 16).int()
    codes = torch.cat((nibbles & 15, nibbles >> 4), dim=-1).view(n, -1, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=blocks.device)
    packed = (codes << shifts).sum(dim=-1, dtype=torch.int64)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).int()
    return packed.view(n, -1), headers


def alexct_iq4xs_sub_scales(headers: torch.Tensor) -> torch.Tensor:
    """Return the 6-bit sub-scales `ls` (uint8 [..., K / 32]) of the headers."""
    high = headers[..., 2].int() | (headers[..., 3].int() << 8)
    group = torch.arange(8, device=headers.device)
    low = (headers[..., 4 + group // 2].int() >> (4 * (group % 2))) & 15
    ls = low | (((high[..., None] >> (2 * group)) & 3) << 4)
    return ls.to(torch.uint8).flatten(-2)


def alexct_iq4xs_group_scales(headers: torch.Tensor) -> torch.Tensor:
    """Exact fp32 scale of every 32-weight group (float32 [..., K / 32])."""
    d = headers[..., :2].contiguous().view(torch.float16).float()
    ls = alexct_iq4xs_sub_scales(headers).view(*headers.shape[:-1], 8)
    return (d * (ls.float() - 32)).flatten(-2)


def alexct_iq4xs_encode(group_scales: torch.Tensor) -> torch.Tensor:
    """Fit headers (uint8 [..., K / 256, 8]) to fp32 group scales [..., K / 32].

    For tables that do not come from a GGUF file. Like llama.cpp, `d` maps the
    largest magnitude in a super-block to -32 and the sub-scales round to it.
    """
    scales = group_scales.float().unflatten(-1, (-1, 8))
    peak = scales.gather(-1, scales.abs().argmax(-1, keepdim=True)).squeeze(-1)
    d = (peak / -32).half()
    inv = torch.where(d == 0, 0.0, 1.0 / d.float())
    ls = (torch.round(scales * inv[..., None]).clamp(-32, 31) + 32).int()
    high = (ls >> 4) << (2 * torch.arange(8, device=ls.device))
    high = high.sum(-1)
    low = ls & 15
    low = low[..., 0::2] | (low[..., 1::2] << 4)
    return torch.cat(
        (
            d[..., None].view(torch.uint8),
            (high & 255)[..., None].to(torch.uint8),
            (high >> 8)[..., None].to(torch.uint8),
            low.to(torch.uint8),
        ),
        dim=-1,
    )


@triton.jit
def _alexct_iq4xs_scales_kernel(headers_ptr, scales_ptr, num_blocks):
    """One program per 64 super-blocks; writes eight fp32 scales each."""
    block = tl.program_id(0) * 64 + tl.arange(0, 64)
    mask = block < num_blocks
    word = tl.load(headers_ptr + block, mask=mask, other=0)
    d = (word & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    high = (word >> 16) & 0xFFFF
    low = word >> 32
    group = tl.arange(0, 8)
    ls = ((low[:, None] >> (4 * group[None, :])) & 15) | (
        ((high[:, None] >> (2 * group[None, :])) & 3) << 4
    )
    tl.store(
        scales_ptr + block[:, None] * 8 + group[None, :],
        d[:, None] * (ls.to(tl.float32) - 32.0),
        mask=mask[:, None],
    )


def alexct_iq4xs_expand_scales(headers: torch.Tensor) -> torch.Tensor:
    """GPU version of `alexct_iq4xs_group_scales` (one launch, no host sync)."""
    if headers.shape[-1] != ALEXCT_IQ4XS_HEADER_BYTES:
        raise ValueError("expected 8-byte IQ4_XS headers")
    words = headers.contiguous().view(torch.int64).view(-1)
    scales = torch.empty(
        *headers.shape[:-1], 8, dtype=torch.float32, device=headers.device
    )
    if words.numel():
        grid = (triton.cdiv(words.numel(), 64),)
        _alexct_iq4xs_scales_kernel[grid](words, scales, words.numel())
    return scales.flatten(-2)
