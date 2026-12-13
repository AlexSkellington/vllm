# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T compact IQ4_XS scales must reproduce llama.cpp bit for bit."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.quantization.utils.humming.alexct_iq4xs import (
    ALEXCT_IQ4NL_LEVELS,
    alexct_iq4xs_encode,
    alexct_iq4xs_expand_scales,
    alexct_iq4xs_group_scales,
    alexct_iq4xs_split_gguf,
)
from vllm.platforms import current_platform


def _gguf_rows(n: int, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, 256, (n, k // 256, 136), dtype=np.uint8)
    d = (rng.standard_normal((n, k // 256)) * 1e-3).astype(np.float16)
    rows[..., :2] = d[..., None].view(np.uint8)
    return rows.reshape(n, -1)


def _llama_cpp_dequant(row: np.ndarray) -> np.ndarray:
    # Literal port of ggml dequantize_row_iq4_xs.
    out = []
    for blk in row.reshape(-1, 136):
        d = np.float32(blk[:2].view(np.float16)[0])
        scales_h = int(blk[2]) | (int(blk[3]) << 8)
        scales_l, qs = blk[4:8], blk[8:]
        for ib in range(8):
            ls = ((int(scales_l[ib // 2]) >> 4 * (ib % 2)) & 0xF) | (
                ((scales_h >> 2 * ib) & 3) << 4
            )
            dl = np.float32(d * np.float32(ls - 32))
            q = qs[16 * ib : 16 * ib + 16]
            low = [dl * np.float32(ALEXCT_IQ4NL_LEVELS[v & 0xF]) for v in q]
            high = [dl * np.float32(ALEXCT_IQ4NL_LEVELS[v >> 4]) for v in q]
            out += low + high
    return np.array(out, dtype=np.float32)


def _dequant(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    idx = ((codes[..., None] >> shifts) & 15).flatten(-2).long()
    levels = torch.tensor(ALEXCT_IQ4NL_LEVELS, dtype=torch.float32)
    return levels[idx] * scales.repeat_interleave(32, dim=-1)


def test_split_matches_llama_cpp():
    rows = _gguf_rows(3, 512)
    codes, headers = alexct_iq4xs_split_gguf(torch.from_numpy(rows))
    assert codes.dtype == torch.int32 and codes.shape == (3, 64)
    assert headers.shape == (3, 2, 8)
    ours = _dequant(codes, alexct_iq4xs_group_scales(headers)).numpy()
    for i in range(3):
        np.testing.assert_array_equal(ours[i], _llama_cpp_dequant(rows[i]))


def test_split_matches_lab_converter():
    path = Path(__file__).parents[2] / "tools/as1/convert_iq4_tensor.py"
    spec = importlib.util.spec_from_file_location("convert_iq4_tensor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = _gguf_rows(4, 1024, seed=1)
    packed, scales = module.convert_iq4(rows, "IQ4_XS")
    codes, headers = alexct_iq4xs_split_gguf(torch.from_numpy(rows))
    np.testing.assert_array_equal(codes.numpy(), packed)
    np.testing.assert_array_equal(alexct_iq4xs_group_scales(headers).numpy(), scales)


def test_encode_round_trip():
    torch.manual_seed(0)
    d = (torch.randn(5, 3) * 1e-3).half()
    ls = torch.randint(0, 64, (5, 3, 8))
    ls[..., 0] = 0  # the largest magnitude is -32 * d, as llama.cpp picks d
    scales = (d.float()[..., None] * (ls - 32).float()).flatten(-2)
    headers = alexct_iq4xs_encode(scales)
    torch.testing.assert_close(
        alexct_iq4xs_group_scales(headers), scales, rtol=0, atol=0
    )
    # Arbitrary scales: half a step, or one step where +32 clamps to +31.
    other = torch.randn(4, 64) * 1e-2
    decoded = alexct_iq4xs_group_scales(alexct_iq4xs_encode(other))
    step = other.unflatten(-1, (-1, 8)).abs().amax(-1, keepdim=True) / 32
    err = (decoded - other).abs().unflatten(-1, (-1, 8))
    assert (err <= step * 0.502).float().mean() > 0.9
    assert (err <= step * 1.002).all()


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Triton kernel needs a GPU"
)
def test_expand_scales_kernel_matches_reference():
    rows = _gguf_rows(37, 2048, seed=2)
    _, headers = alexct_iq4xs_split_gguf(torch.from_numpy(rows))
    expected = alexct_iq4xs_group_scales(headers)
    got = alexct_iq4xs_expand_scales(headers.cuda()).cpu()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
