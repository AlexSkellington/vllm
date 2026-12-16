# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IQ4_NL KV writer scale search (VLLM_IQ4_NL_KV_SEARCH) never fits worse.

Runs on CPU under TRITON_INTERPRET=1 (arithmetic codebook decode) and on CUDA.
"""

import os

import pytest
import torch

from vllm.v1.attention.ops.iq4_nl_kv import _CODEBOOK, _store_iq4_nl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if not INTERPRET and not torch.cuda.is_available():
    pytest.skip("needs CUDA or TRITON_INTERPRET=1", allow_module_level=True)


def _write(rows: torch.Tensor, search: int) -> torch.Tensor:
    tokens, heads, dim = rows.shape
    cache = torch.zeros(tokens, 1, heads, dim // 32 * 18, dtype=torch.uint8)
    cache = cache.to(rows.device)
    slots = torch.arange(tokens, device=rows.device)
    _store_iq4_nl[(tokens, heads)](
        cache,
        cache,
        slots,
        rows,
        rows,
        *cache.stride()[:3],
        *rows.stride(),
        tokens,
        PAGE_SIZE=1,
        HEAD_DIM=dim,
        SEARCH=search,
        EMULATE=INTERPRET,
    )
    groups = cache[:, 0].unflatten(-1, (dim // 32, 18))
    scale = groups[..., :2].contiguous().view(torch.float16).float()
    codes = torch.cat((groups[..., 2:] & 15, groups[..., 2:] >> 4), -1).long()
    return torch.tensor(_CODEBOOK, device=rows.device)[codes] * scale


@pytest.mark.parametrize("search", [1, 7])
def test_search_fit_not_worse(search):
    device = "cpu" if INTERPRET else "cuda"
    torch.manual_seed(0)
    rows = torch.randn(16, 2, 256, device=device)
    rows[:, :, ::7] *= 6.0  # outlier channels, as in post-RoPE keys
    rows[0, 0, :32] = 0.0  # an all-zero group stays zero
    rows = rows.bfloat16()
    x = rows.float().unflatten(-1, (8, 32))

    def weighted_error(decoded):
        return ((x - decoded) ** 2 * x * x).sum(-1)

    base = weighted_error(_write(rows, 0))
    searched = weighted_error(_write(rows, search))
    # fp16 scale rounding can cost a hair on single groups, never on the total.
    assert (searched <= base * 1.001 + 1e-6).all()
    assert searched.sum() < base.sum()
    assert searched[0, 0, 0] == 0
