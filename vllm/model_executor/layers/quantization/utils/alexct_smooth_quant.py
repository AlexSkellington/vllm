# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T: per-token int8 activation quantization with the SmoothQuant
divisor applied in the same kernel.

codes[m, k] = rint(x[m, k] * inv_s[k] * 127 / amax_m), scale_m = amax_m / 127,
amax_m = max_k |x[m, k] * inv_s[k]|. One launch per linear, the launch a
dynamic per-token quantization needs anyway, so smoothing adds no runtime op
and no extra pass over the activation; inv_s (4 bytes per input channel) is
the only extra read.

Output layout matches `lab_activation.quantize_for_integer_mma` (Humming's
row-major int8 codes and fp32 per-token scales [rows, 1], allocated with the
row count padded to 4 because Humming may load a full vector at the last
row), so Humming W8A8 consumes it directly; CUTLASS scaled_mm takes the
same tensors.
"""

import torch

from vllm.model_executor.layers.quantization.utils.alexct_w8a8_math import (
    smooth_quant_int8_ref,
)
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _alexct_smooth_quant_int8(
    x_ptr,
    inv_ptr,
    codes_ptr,
    scales_ptr,
    K,
    stride_xm,
    stride_cm,
    HAS_INV: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_xm
    c_row = codes_ptr + row * stride_cm
    amax = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        mask = cols < K
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_INV:
            x = x * tl.load(inv_ptr + cols, mask=mask, other=0.0)
        amax = tl.maximum(amax, tl.abs(x))
    peak = tl.max(amax, axis=0)
    safe = tl.where(peak > 0, peak, 1.0)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        mask = cols < K
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_INV:
            x = x * tl.load(inv_ptr + cols, mask=mask, other=0.0)
        # Exact division keeps codes identical to the torch reference.
        q = tl.extra.cuda.libdevice.rint(tl.math.div_rn(x * 127.0, safe))
        q = tl.clamp(q, -127.0, 127.0)
        tl.store(c_row + cols, q.to(tl.int8), mask=mask)
    tl.store(scales_ptr + row, peak * (1.0 / 127.0))


def alexct_smooth_quant_int8(
    x: torch.Tensor, inv_smooth: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize x [M, K] (bf16/fp16/fp32) -> (codes int8 [M, K], scales fp32 [M, 1])."""
    if x.dim() != 2:
        x = x.reshape(-1, x.shape[-1])
    if not (x.is_cuda and HAS_TRITON):
        return smooth_quant_int8_ref(x, inv_smooth)
    if x.stride(-1) != 1:
        x = x.contiguous()
    rows, k = x.shape
    codes = torch.empty((rows, k), dtype=torch.int8, device=x.device)
    padded = triton.cdiv(rows, 4) * 4
    scales = torch.empty((padded, 1), dtype=torch.float32, device=x.device)[:rows]
    if rows == 0:
        return codes, scales
    block_k = min(triton.next_power_of_2(k), 4096)
    _alexct_smooth_quant_int8[(rows,)](
        x,
        inv_smooth if inv_smooth is not None else x,
        codes,
        scales,
        k,
        x.stride(0),
        codes.stride(0),
        HAS_INV=inv_smooth is not None,
        BLOCK_K=block_k,
        num_warps=4 if block_k <= 2048 else 8,
    )
    return codes, scales
