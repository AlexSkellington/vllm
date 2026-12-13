# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Indexed GDN prefill (initial state read from the cache rows) must match the
gather + zero-fill path bit for bit, including a padded hybrid row stride.

Runs on CUDA, or on CPU under TRITON_INTERPRET=1 with the lab stub."""

import os

import pytest
import torch

from vllm.third_party.flash_linear_attention.ops.chunk import (
    chunk_gated_delta_rule_fwd,
    indexed_chunk_gated_delta_rule,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# The Triton CPU interpreter truncates fp32 -> bf16 casts; GPUs round to
# nearest even like torch, so the comparison is exact there.
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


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


def _fwd_h_autotuner():
    from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64 as kernel,
    )

    fn = kernel
    while not hasattr(fn, "configs"):
        fn = fn.fn
    return fn


@pytest.mark.parametrize("retune", [False, True])
@pytest.mark.parametrize("cache_dtype", [torch.float32, torch.bfloat16])
def test_indexed_final_state_in_cache(cache_dtype, retune, monkeypatch):
    """VLLM_GDN_INDEXED_FINAL_STATE: the kernel writes final states into the
    cache rows exactly as scatter_states would, and skips the null row.

    AS1 2026-12-12: the bf16 case failed in a full run and passed alone. The
    autotune key includes every tensor dtype, so with a bf16 cache the
    in-place call (bf16 `ht`) is a new key and the tuner benchmarked the
    in-place kernel, advancing the cache rows once per launch; with
    TRITON_CACHE_AUTOTUNING=1 (vLLM's default) later processes read the
    tuned config from disk and passed. `retune` forces that first-call
    tuning here so the test is deterministic either way."""
    lens = [5, 70, 1, 20]
    H, Hg, K, V = 4, 2, 128, 128
    rows, pad, null_row = 8, 64, 0
    cu, q, k, v, g, beta, cache = _inputs(lens, H, Hg, K, V, rows, pad)
    # One buffer per cache dtype with zeroed row padding, so writes outside
    # a row's [H, V, K] state show up.
    buf = torch.zeros(rows, H * V * K + pad, dtype=cache_dtype, device=DEVICE)
    buf[:, : H * V * K] = cache.reshape(rows, -1).to(cache_dtype)
    cache = buf[:, : H * V * K].view(rows, H, V, K)
    idx = torch.tensor([5, 2, null_row, 7], dtype=torch.int32, device=DEVICE)
    has = torch.tensor([True, False, False, True], device=DEVICE)
    ref_cache = cache.clone()
    o_ref, ht_ref = indexed_chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=cache.clone(),
        initial_state_indices=idx,
        initial_state_mask=has,
        cu_seqlens=cu,
        chunk_indices=None,
        chunk_offsets=None,
    )
    for i, r in enumerate(idx.tolist()):
        if r != null_row:
            ref_cache[r] = ht_ref[i].to(cache_dtype)
    if retune:
        tuner = _fwd_h_autotuner()
        if len(tuner.configs) < 2:
            pytest.skip("fwd_h config pinned, nothing to tune")
        monkeypatch.setattr(tuner, "cache", {})
        monkeypatch.setattr(tuner, "cache_results", False)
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
        final_state_in_cache=True,
        final_state_null_row=null_row,
    )
    assert ht is None
    assert not buf[:, H * V * K :].any(), "write outside a cache row"
    torch.testing.assert_close(o, o_ref, rtol=0, atol=0)
    lossy = INTERPRET and cache_dtype == torch.bfloat16
    torch.testing.assert_close(
        cache, ref_cache, rtol=2**-7 if lossy else 0, atol=0 if not lossy else 1e-6
    )
