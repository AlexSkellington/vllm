# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Indexed GDN prefill (initial state read from the cache rows) must match the
gather + zero-fill path bit for bit, including a padded hybrid row stride.

Runs on CUDA, or on CPU under TRITON_INTERPRET=1 with the lab stub."""

import pytest
import torch

from vllm.third_party.flash_linear_attention.ops.chunk import (
    chunk_gated_delta_rule_fwd,
    indexed_chunk_gated_delta_rule,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _inputs(lens, H, Hg, K, V, rows, pad, seed=0):
    torch.manual_seed(seed)
    T = sum(lens)
    cu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32)
    q = torch.randn(1, T, Hg, K, dtype=torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(1, T, Hg, K), dim=-1).bfloat16()
    v = torch.randn(1, T, H, V, dtype=torch.bfloat16)
    g = torch.nn.functional.logsigmoid(torch.randn(1, T, H)).float()
    beta = torch.rand(1, T, H).sigmoid().bfloat16()
    buf = torch.randn(rows, H * V * K + pad, dtype=torch.float32)
    tensors = [t.to(DEVICE) for t in (cu, q, k, v, g, beta, buf)]
    cu, q, k, v, g, beta, buf = tensors
    cache = buf[:, : H * V * K].view(rows, H, V, K)
    return cu, q, k, v, g, beta, cache


@pytest.mark.parametrize("lens", [[5, 70, 20], [1], [64, 64]])
@pytest.mark.parametrize("pad", [0, 64])
def test_indexed_matches_gather(lens, pad):
    H, Hg, K, V = 4, 2, 128, 128
    rows = 8
    cu, q, k, v, g, beta, cache = _inputs(lens, H, Hg, K, V, rows, pad)
    n = len(lens)
    idx = torch.arange(rows - 1, rows - 1 - n, -1, dtype=torch.int32, device=DEVICE)
    has = torch.tensor([i % 2 == 0 for i in range(n)], device=DEVICE)
    h0 = cache[idx.long()].clone()
    h0[~has] = 0
    _, o_ref, _, ht_ref, *_ = chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=K**-0.5,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu,
    )
    o, ht = indexed_chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=cache,
        initial_state_indices=idx,
        initial_state_mask=has,
        cu_seqlens=cu,
        chunk_indices=None,
        chunk_offsets=None,
    )
    torch.testing.assert_close(o, o_ref, rtol=0, atol=0)
    torch.testing.assert_close(ht, ht_ref, rtol=0, atol=0)
