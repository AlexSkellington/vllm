# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""dp4a IQ4_NL QK scorer against an exact integer reference.

Runs on CPU under TRITON_INTERPRET=1 (arithmetic emulation of dp4a and the
PRMT LUT) and on CUDA with the inline PTX.
"""

import os

import pytest
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.iq4_nl_kv import _CODEBOOK, score_iq4_dp4a

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if not INTERPRET and not torch.cuda.is_available():
    pytest.skip("needs CUDA or TRITON_INTERPRET=1", allow_module_level=True)


@triton.jit
def _score_kernel(
    q,
    q_rows_valid,
    cache,
    n_valid,
    out,
    ROW_BYTES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PLANAR: tl.constexpr,
    EMULATE: tl.constexpr,
):
    m = tl.arange(0, BLOCK_M)
    n = tl.arange(0, BLOCK_N)
    scores = score_iq4_dp4a(
        q + m * HEAD_DIM,
        m < q_rows_valid,
        cache + n * ROW_BYTES,
        n < n_valid,
        BLOCK_M,
        BLOCK_N,
        HEAD_DIM,
        PLANAR,
        EMULATE,
    )
    tl.store(out + m[:, None] * BLOCK_N + n[None, :], scores)


def _pack_rows(codes, scales, planar):
    """Pack codes (N, G, 32) in [0, 16) and fp16 scales (N, G) as uint8 rows."""
    payload = (codes[..., :16] | (codes[..., 16:] << 4)).to(torch.uint8)
    scale_bytes = scales.contiguous().view(torch.uint8).unflatten(-1, (-1, 2))
    if planar:
        return torch.cat((scale_bytes.flatten(1), payload.flatten(1)), dim=1)
    return torch.cat((scale_bytes, payload), dim=-1).flatten(1)


@pytest.mark.parametrize("planar", [False, True])
@pytest.mark.parametrize("block_m,m_valid", [(8, 8), (16, 5)])
def test_score_iq4_dp4a_matches_integer_reference(planar, block_m, m_valid):
    torch.manual_seed(5)
    head_dim, block_n, n_valid = 256, 32, 27
    groups = head_dim // 32
    device = "cpu" if INTERPRET else "cuda"
    codes = torch.randint(0, 16, (block_n, groups, 32))
    scales = (torch.rand(block_n, groups) * 0.2 + 0.01).half()
    scales[3, 2] = 0  # an all-zero group
    cache = _pack_rows(codes, scales, planar).to(device)
    q = torch.randn(block_m, head_dim) * 3
    q[1, 64:96] = 0  # a query group with no energy
    q = q.bfloat16()

    out = torch.empty(block_m, block_n, device=device)
    _score_kernel[(1,)](
        q.to(device),
        m_valid,
        cache,
        n_valid,
        out,
        ROW_BYTES=groups * 18,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        PLANAR=planar,
        EMULATE=INTERPRET,
    )

    qg = q.float().unflatten(-1, (groups, 32))
    amax = qg.abs().amax(-1)
    q_scale = torch.where(amax > 0, amax / 127, torch.ones_like(amax))
    q_int = torch.round(qg / q_scale[..., None]).clamp(-127, 127)
    levels = torch.tensor(_CODEBOOK, dtype=torch.float64)[codes]
    dots = torch.einsum("mgd,ngd->mng", q_int.double(), levels)
    expected = (dots * q_scale[:, None] * scales.double()[None]).sum(-1)
    expected[m_valid:] = 0
    expected[:, n_valid:] = 0
    torch.testing.assert_close(out.cpu().double(), expected, rtol=1e-5, atol=1e-4)
