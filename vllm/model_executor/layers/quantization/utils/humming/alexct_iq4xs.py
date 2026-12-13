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

With VLLM_ALEXCT_IQ4XS=compact, INT8-activation Humming linear layers and
MoE experts of IQ4_XS checkpoints (observer "alexct_iq4xs" / "lab_iq4xs") keep
these headers on the GPU as their group scales (Humming scale dtype
"alexct_iq4xs_hdr") and the GEMM decodes them; other layers keep float group
scales. The loaded fp32 scale
storage stays allocated (weight reload keeps it), so this saves GEMM bandwidth,
not memory.
"""

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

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
    return _alexct_iq4xs_pack(d, ls)


def alexct_iq4xs_encode_exact(group_scales: torch.Tensor) -> torch.Tensor | None:
    """Headers (uint8 [..., K / 256, 8]) that decode to `group_scales` (fp32
    [..., K / 32]) bit for bit, or None if a super-block has no such header.

    Scales that came from IQ4_XS (d * (ls - 32) in fp32, as the lab converter
    writes them) always have one: for the largest magnitude s = d * m, d = s / m
    is exact for the right m, and every other scale is then an integer multiple
    of d. Candidates are checked by multiplication only: CUDA divides by a
    Python scalar as a multiply by its reciprocal, which is not exact. Runs at
    load time; it syncs with the device.
    """
    scales = group_scales.float().unflatten(-1, (-1, 8))
    flat = scales.reshape(-1, 8)
    peak = flat.gather(-1, flat.abs().argmax(-1, keepdim=True))
    d = torch.zeros(flat.shape[0], dtype=torch.float16, device=flat.device)
    ls = torch.full_like(flat, 32, dtype=torch.int32)
    todo = peak.squeeze(-1) != 0
    for m in (-32, *range(31, 0, -1), *range(-31, 0)):
        idx = todo.nonzero().squeeze(-1)
        if idx.numel() == 0:
            break
        cand = (peak[idx] / m).half().float()
        q = torch.round(flat[idx] / cand)
        ok = ((cand * q == flat[idx]) & (q >= -32) & (q <= 31)).all(-1)
        d[idx[ok]] = cand[ok].squeeze(-1).half()
        ls[idx[ok]] = (q[ok] + 32).int()
        todo[idx[ok]] = False
    if todo.any():
        return None
    return _alexct_iq4xs_pack(d.view(scales.shape[:-1]), ls.view(scales.shape))


def alexct_iq4xs_group_bytes(headers: torch.Tensor) -> torch.Tensor:
    """Headers as one byte per 32-weight group (uint8 [..., K / 32]): group g
    holds byte g % 8 of its super-block's header. This is the weight-scale
    tensor of the Humming scale dtype "alexct_iq4xs_hdr"."""
    return headers.flatten(-2)


def alexct_iq4xs_compact_enabled() -> bool:
    return os.environ.get("VLLM_ALEXCT_IQ4XS", "").lower() == "compact"


def _compact_headers(scale: torch.Tensor, k: int) -> torch.Tensor | None:
    """Header bytes for fp32 group scales [..., K / 32] of an INT8-activation
    GEMM with K per partition `k`, or None where the kernel cannot use them."""
    from vllm.platforms import current_platform

    capability = current_platform.get_device_capability()
    if (
        scale.dtype != torch.float32
        or capability is None
        or not 80 <= capability.to_int() < 90
        or k != scale.shape[-1] * ALEXCT_IQ4XS_GROUP
        or k % ALEXCT_IQ4XS_BLOCK
    ):
        return None
    headers = alexct_iq4xs_encode_exact(scale)
    if headers is None:
        logger.warning_once(
            "IQ4_XS scales without an exact fp16 * 6-bit form; keeping float scales"
        )
        return None
    return alexct_iq4xs_group_bytes(headers)


def alexct_iq4xs_compact_layer_scales(layer: torch.nn.Module) -> bool:
    """Replace the fp32 group scales `weight_scale` [N, K / 32] of a Humming
    linear layer by IQ4_XS header bytes, when the GEMM can decode them (INT8
    MMA on SM80-SM89, whole super-blocks in K, exact headers). Returns whether
    it did; otherwise the float scales stay as they are."""
    from vllm.model_executor.utils import replace_parameter

    input_quant = getattr(layer, "_humming_input_quant_config", None) or {}
    scale = layer.weight_scale.data
    k = getattr(layer, "input_size_per_partition", scale.shape[-1] * 32)
    if input_quant.get("num_bits") != 8:
        return False
    if (header := _compact_headers(scale, k)) is None:
        return False
    replace_parameter(layer, "weight_scale", header)
    return True


def alexct_iq4xs_compact_moe_scales(layer: torch.nn.Module) -> bool:
    """MoE version of `alexct_iq4xs_compact_layer_scales` for the expert-major
    `w13_weight_scale` / `w2_weight_scale` [E, N, K / 32]: both or neither."""
    from vllm.model_executor.layers.quantization.utils.humming.moe import (
        humming_moe_input_schema,
    )
    from vllm.model_executor.utils import replace_parameter

    if str(humming_moe_input_schema(layer)[0].a_dtype) != "int8":
        return False
    config = layer.moe_config
    names = {"w13": config.hidden_dim, "w2": config.intermediate_size_per_partition}
    headers = {}
    for name, k in names.items():
        header = _compact_headers(getattr(layer, f"{name}_weight_scale").data, k)
        if header is None:
            return False
        headers[name] = header
    for name, header in headers.items():
        replace_parameter(layer, f"{name}_weight_scale", header)
    return True


def _alexct_iq4xs_pack(d: torch.Tensor, ls: torch.Tensor) -> torch.Tensor:
    """fp16 d [...] and 6-bit ls [..., 8] -> GGUF headers uint8 [..., 8]."""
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
