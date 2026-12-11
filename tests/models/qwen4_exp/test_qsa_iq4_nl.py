# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise Qwen4's packed cache layout, writer and sparse attention dispatch."""

import pytest
import torch
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode, get_kv_quant_mode


def test_iq4_nl_page_accounting():
    mode = get_kv_quant_mode("qsa_iq4_nl")
    assert mode == KVQuantMode.QSA_IQ4_NL
    assert not mode.is_per_token_head
    spec = AttentionSpec(
        block_size=16,
        head_size=256,
        num_kv_heads=2,
        dtype=torch.uint8,
        kv_quant_mode=mode,
    )
    assert spec.state_content_size_bytes == 288
    assert spec.page_size_bytes == 16 * 2 * 288


def test_iq4_nl_workspace_budget():
    from vllm.models.qwen4_exp.nvidia.ops.qsa_iq4_nl import iq4_nl_split_workspace_bytes

    assert iq4_nl_split_workspace_bytes(4096, 6, 8, 256) == 4096 * 2 * 8 * 257 * 4
    assert iq4_nl_split_workspace_bytes(512, 64, 8, 256) == 64 * 32 * 8 * 257 * 4


def unpack_iq4_nl(packed):
    codebook = torch.tensor(
        [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
        dtype=torch.float32,
        device=packed.device,
    )
    groups = packed.unflatten(-1, (-1, 18))
    scale = groups[..., :2].contiguous().view(torch.float16).float()
    payload = groups[..., 2:].long()
    codes = torch.cat((payload & 15, payload >> 4), dim=-1)
    return (codebook[codes] * scale).flatten(-2).to(torch.bfloat16)


def reference_iq4_nl(rows):
    codebook = torch.tensor(
        [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
        dtype=torch.float32,
        device=rows.device,
    )
    groups = rows.float().unflatten(-1, (-1, 32))
    groups = torch.where(groups.isfinite(), groups, 0)
    amax = groups.abs().argmax(dim=-1, keepdim=True)
    signed = groups.gather(-1, amax)
    active = signed.abs() >= 1e-15
    scale = torch.where(active, signed / -127, 1)
    norm = groups / scale
    midpoints = (codebook[:-1] + codebook[1:]) * 0.5
    codes = torch.bucketize(norm, midpoints, right=True)
    level = codebook[codes]
    product = norm * level
    denom = product.square().sum(-1, keepdim=True)
    weight_fit = (product * norm.square()).sum(-1, keepdim=True) / torch.where(
        denom > 0, denom, 1
    )
    scales = torch.where(active, (scale * weight_fit).clamp(-65504, 65504), 0)
    return (level * scales.half().float()).flatten(-2).bfloat16()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA SM86")
@pytest.mark.parametrize("prefill", [False, True])
def test_paged_iq4_nl_qsa(prefill):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
    from vllm.models.qwen4_exp.nvidia.ops.qsa_iq4_nl import qsa_store_iq4_nl_cache

    if torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("requires NVIDIA SM86")
    torch.manual_seed(117)
    device = "cuda"
    head_size, pages, page_size, kv_heads = 256, 4, 32, 2
    keys = torch.randn(
        pages * page_size, kv_heads, head_size, device=device, dtype=torch.bfloat16
    )
    values = torch.randn_like(keys)
    keys[0, :, :32] = 0
    keys[1, 1, 0] = float("nan")
    keys[2, 0, 0] = float("inf")
    slots = torch.arange(pages * page_size, device=device, dtype=torch.int64)
    # Mirror the allocator's [pages, kv_heads, tokens, K|V] view.
    storage = torch.full(
        (pages, kv_heads, page_size, 288), 0xA5, dtype=torch.uint8, device=device
    )
    key_cache, value_cache = storage.transpose(1, 2).split(144, dim=-1)
    qsa_store_iq4_nl_cache(key_cache, slots, keys)
    qsa_store_iq4_nl_cache(value_cache, slots, values)
    saved = storage.clone()
    ignored = torch.tensor([-1, pages * page_size], dtype=torch.int64, device=device)
    qsa_store_iq4_nl_cache(key_cache, ignored, keys[:2])
    torch.testing.assert_close(saved, storage, atol=0, rtol=0)

    real_keys = unpack_iq4_nl(key_cache)
    real_values = unpack_iq4_nl(value_cache)
    for real, ref in ((real_keys, keys), (real_values, values)):
        expected = reference_iq4_nl(ref).view_as(real)
        torch.testing.assert_close(real, expected, atol=0.003, rtol=0.006)
    table = torch.tensor([[2, 0, 1], [3, 1, 0]], device=device, dtype=torch.int32)
    positions = torch.tensor([2, 35, 71, 77], device=device, dtype=torch.int64)
    ids = torch.tensor(
        [[0, -1, -1], [3, 0, 1], [7, 1, 2], [6, 3, 0]], device=device, dtype=torch.int32
    )
    requests = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.int32)
    q = torch.randn(4, 16, head_size, device=device, dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    args = (ids, table, requests, prefill)
    kwargs = dict(output_gate=gate, positions=positions, compress_ratio=8)
    actual = qsa_sparse_paged_attention(
        q, key_cache, value_cache, *args, iq4_nl=True, **kwargs
    )
    expected = qsa_sparse_paged_attention(
        q, real_keys.contiguous(), real_values.contiguous(), *args, **kwargs
    )
    assert actual.isfinite().all()
    diff = (actual.float() - expected.float()).abs()
    print(
        "q8 attention accuracy", float(diff.max()), float(diff.square().mean().sqrt())
    )
    torch.testing.assert_close(actual, expected, atol=0.009, rtol=0.03)
