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
    alexct_iq4xs_compact_layer_scales,
    alexct_iq4xs_encode,
    alexct_iq4xs_encode_exact,
    alexct_iq4xs_expand_scales,
    alexct_iq4xs_group_bytes,
    alexct_iq4xs_group_scales,
    alexct_iq4xs_split_gguf,
    alexct_iq4xs_sub_scales,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.import_utils import has_humming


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


def _cuda_scalar_division(monkeypatch) -> None:
    """Divide float32 tensors by Python numbers the way CUDA does: a multiply
    by the float32 reciprocal, which is not always the exact quotient."""
    true_div = torch.Tensor.__truediv__

    def div(self, other):
        if isinstance(other, (int, float)) and self.dtype == torch.float32:
            return self * (torch.tensor(1.0) / torch.tensor(float(other)))
        return true_div(self, other)

    monkeypatch.setattr(torch.Tensor, "__truediv__", div)


@pytest.mark.parametrize("cuda_division", [False, True])
def test_encode_exact_recovers_iq4xs_scales(cuda_division, monkeypatch):
    if cuda_division:
        _cuda_scalar_division(monkeypatch)
    rows = _gguf_rows(6, 1024, seed=3)
    rows.reshape(6, -1, 136)[0, 1, :2] = 0  # d == 0 super-block
    _, headers = alexct_iq4xs_split_gguf(torch.from_numpy(rows))
    scales = alexct_iq4xs_group_scales(headers)
    exact = alexct_iq4xs_encode_exact(scales)
    assert exact is not None and exact.shape == headers.shape
    torch.testing.assert_close(alexct_iq4xs_group_scales(exact), scales, rtol=0, atol=0)
    assert alexct_iq4xs_encode_exact(torch.randn(2, 64) * 1e-2) is None


def test_group_bytes_are_header_byte_g_mod_8():
    _, headers = alexct_iq4xs_split_gguf(torch.from_numpy(_gguf_rows(2, 512)))
    group_bytes = alexct_iq4xs_group_bytes(headers)
    assert group_bytes.shape == (2, 16) and group_bytes.dtype == torch.uint8
    for g in range(16):
        torch.testing.assert_close(group_bytes[:, g], headers[:, g // 8, g % 8])


def test_header_gather_matches_scales():
    """CPU model of the S2R gather in lab_humming_include loader_bs.cuh: each
    uint32 holds one byte (row) of four channels; rows 0-1 give d, rows 2-7 ls."""
    n, k = 64, 768
    _, headers = alexct_iq4xs_split_gguf(torch.from_numpy(_gguf_rows(n, k, seed=4)))
    rows = alexct_iq4xs_group_bytes(headers).T.contiguous().numpy()
    words = rows.view(np.uint32)  # [K / 32, N / 4]
    ls_ref = alexct_iq4xs_sub_scales(headers).T.numpy()
    scales_ref = alexct_iq4xs_group_scales(headers).T.numpy()
    for group in range(k // 32):
        base, sub = words[group // 8 * 8 :], group % 8
        high = (base[2 + sub // 4] >> np.uint32(2 * (sub % 4))) & 0x03030303
        low = (base[4 + sub // 2] >> np.uint32(4 * (sub % 2))) & 0x0F0F0F0F
        ls = (low | (high << 4)).view(np.uint8)
        d = np.stack([base[0].view(np.uint8), base[1].view(np.uint8)], -1)
        d = d.reshape(-1).view(np.float16).astype(np.float32)
        np.testing.assert_array_equal(ls, ls_ref[group])
        np.testing.assert_array_equal(
            d * (ls.astype(np.float32) - 32), scales_ref[group]
        )


class _Sm86:
    """Device info of an RTX 3090 for Humming code paths run on the CPU."""

    def __init__(self, index=0):
        pass

    index, name, is_ppu, sm_count = 0, "NVIDIA GeForce RTX 3090", False, 82
    sm_version, sm_major, sm_minor = 86, 8, 6
    max_smem_size, max_threads_per_block = 101376, 1024
    l2_cache_size, max_registers_per_sm, memory_bandwidth_gbps = 6 << 20, 65536, 936
    tensorcore_tops = {"float16": 71, "bfloat16": 71, "int8": 284, "int4": 568}


def _fake_sm86(monkeypatch) -> None:
    import humming.device

    extension = type("Extension", (), {"_DeviceInfo": _Sm86})
    monkeypatch.setattr(humming.device, "_get_device_info_extension", lambda: extension)
    monkeypatch.setattr(humming.device, "get_device_index", lambda *a: 0)
    monkeypatch.setattr(humming.device.DeviceInfo, "_instances", {})
    monkeypatch.setattr(humming.device.current_device, "_value", None)
    monkeypatch.setattr(
        current_platform,
        "get_device_capability",
        lambda *a, **k: DeviceCapability(8, 6),
    )


class _StopAtTransform(Exception):
    pass


@pytest.mark.skipif(not has_humming(), reason="needs Humming")
@pytest.mark.parametrize("compact", [False, True])
def test_compact_layer_config_without_gpu(compact, monkeypatch):
    """The Humming linear kernel's layer config uses the header dtype for a
    compact layer on SM86, with CUDA division semantics but no GPU."""
    import contextlib

    import humming.transform

    from vllm.model_executor.kernels.linear.mixed_precision.humming import (
        HummingLinearKernel,
    )
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearLayerConfig,
    )
    from vllm.scalar_type import scalar_types

    seen = {}

    def transform(config, tensors, **kwargs):
        seen["config"], seen["tensors"] = config, tensors
        raise _StopAtTransform

    _cuda_scalar_division(monkeypatch)
    _fake_sm86(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(humming.transform, "DeviceInfo", _Sm86)
    monkeypatch.setattr(humming.transform, "transform_humming_tensors", transform)

    n, k = 256, 512
    codes, headers = alexct_iq4xs_split_gguf(torch.from_numpy(_gguf_rows(n, k, 5)))
    layer = _iq4xs_linear(codes, alexct_iq4xs_group_scales(headers), 0, "cpu")
    layer._alexct_iq4xs = compact
    config = MPLinearLayerConfig(
        full_weight_shape=(k, n),
        partition_weight_shape=(k, n),
        weight_type=scalar_types.uint4b8,
        act_type=torch.bfloat16,
        group_size=32,
        zero_points=False,
    )
    kernel = HummingLinearKernel(config, "weight_packed", "weight_scale")
    with pytest.raises(_StopAtTransform):
        kernel.process_weights_after_loading(layer)
    assert (str(seen["config"].bs_dtype) == "alexct_iq4xs_hdr") == compact
    scale = seen["tensors"]["weight_scale"]
    assert scale.dtype == (torch.uint8 if compact else torch.bfloat16)


@pytest.mark.skipif(not has_humming(), reason="needs Humming")
def test_fit_tuning_uses_whole_super_blocks(monkeypatch):
    from humming import dtypes
    from humming.config import GemmType, LayerConfig
    from humming.utils.smem import estimate_smem_size_layer

    from vllm.utils import _lab_humming_cache
    from vllm.utils._lab_humming_iq4xs import fit_tuning

    _fake_sm86(monkeypatch)
    _lab_humming_cache.install()

    layer = LayerConfig(
        sm_version=86,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.DataType.from_str("iq4nl"),
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.DataType.from_str("alexct_iq4xs_hdr"),
        shape_n=5120,
        shape_k=5120,
        weight_scale_group_size=32,
        input_quant_mode="dynamic_token",
    )
    assert not layer.use_int_weight_scale
    max_smem = 99 * 1024
    config = {
        "block_shape": (64, 256, 128),
        "warp_shape": (64, 32, 128),
        "num_stages": 3,
        "num_ctas_per_sm": 1,
    }
    fit = fit_tuning(layer, config, GemmType.DENSE, max_smem, 82)
    (bm, bn, bk), (wm, wn, wk) = fit["block_shape"], fit["warp_shape"]
    assert bk == 256 and bk % wk == 0 and wn % 32 == 0
    assert (bm // wm) * (bn // wn) * (bk // wk) == 8  # same warp count
    smem = estimate_smem_size_layer(
        layer, (bm, bn, bk), GemmType.DENSE, fit["num_stages"], warp_shape=(wm, wn, wk)
    )
    assert smem <= max_smem


def _iq4xs_linear(
    codes: torch.Tensor, scales: torch.Tensor, act_group: int, device: str = "cuda"
):
    layer = torch.nn.Module()
    n, k = codes.shape[0], codes.shape[1] * 8
    layer.weight_packed = torch.nn.Parameter(codes.to(device), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales.to(device), requires_grad=False)
    layer.weight_packed.input_dim, layer.weight_packed.output_dim = 1, 0
    layer.weight_scale.output_dim = 0
    layer.input_size = layer.input_size_per_partition = k
    layer.output_partition_sizes = [n]
    layer.params_dtype = torch.bfloat16
    layer.has_bias = False
    layer._lab_codebook = "iq4nl"
    layer._humming_input_quant_config = {
        "num_bits": 8,
        "type": "int",
        "strategy": "group" if act_group else "token",
        "symmetric": True,
        "dynamic": True,
        "group_size": act_group,
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
    }
    return layer


@pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and has_humming()
        and current_platform.has_device_capability(80)
        and not current_platform.has_device_capability(90)
    ),
    reason="compact IQ4_XS GEMM needs Humming INT8 MMA on SM80-SM89",
)
@pytest.mark.parametrize("m", [1, 33, 300])
@pytest.mark.parametrize("act_group", [0, 128])
def test_compact_gemm_matches_float_scales(m, act_group):
    from vllm.model_executor.kernels.linear.mixed_precision.humming import (
        HummingLinearKernel,
    )
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearLayerConfig,
    )
    from vllm.scalar_type import scalar_types

    n, k = 768, 1536
    codes, headers = alexct_iq4xs_split_gguf(torch.from_numpy(_gguf_rows(n, k, 5)))
    scales = alexct_iq4xs_group_scales(headers)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    config = MPLinearLayerConfig(
        full_weight_shape=(k, n),
        partition_weight_shape=(k, n),
        weight_type=scalar_types.uint4b8,
        act_type=torch.bfloat16,
        group_size=32,
        zero_points=False,
    )
    outputs = []
    for compact in (False, True):
        layer = _iq4xs_linear(codes, scales, act_group)
        layer._alexct_iq4xs = compact
        kernel = HummingLinearKernel(config, "weight_packed", "weight_scale")
        kernel.process_weights_after_loading(layer)
        bs_dtype = str(kernel.layer_config.bs_dtype)
        assert (bs_dtype == "alexct_iq4xs_hdr") == compact
        outputs.append(kernel.apply_weights(layer, x).float())

    # Same weights and activation quantization; only tiling and the scale
    # source differ, so the outputs agree to accumulation-order rounding.
    ref, got = outputs
    weight = _dequant(codes, scales)
    expected = x.float().cpu() @ weight.T
    tol = expected.abs().amax().item() * 2e-2
    torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=1e-2, atol=tol / 4)
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=tol)


@pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and has_humming()
        and current_platform.has_device_capability(80)
        and not current_platform.has_device_capability(90)
    ),
    reason="compact IQ4_XS GEMM needs Humming INT8 MMA on SM80-SM89",
)
@pytest.mark.parametrize("m_per_expert", [1, 8, 64])
@pytest.mark.parametrize("n, k", [(512, 2048), (2048, 256)])
def test_compact_moe_gemm_matches_float_scales(m_per_expert, n, k):
    """Indexed MoE GEMM (W4A8, token activations) with header scales matches
    float scales; shapes are Qwen4 w13 / w2 per TP2 partition."""
    import humming.tune as tune
    from humming.forward import humming_forward
    from humming.schema import HummingInputSchema, HummingWeightSchema
    from humming.testing.data import generate_moe_tensors
    from humming.transform import prepare_and_transform_humming_tensors

    from vllm.utils import _lab_humming_cache

    _lab_humming_cache.install()
    num_experts, top_k = 4, 2
    rows = _gguf_rows(num_experts * n, k, 11)
    codes, headers = alexct_iq4xs_split_gguf(torch.from_numpy(rows))
    scales = alexct_iq4xs_group_scales(headers)
    tokens = m_per_expert * num_experts // top_k
    flat_ids = torch.arange(tokens * top_k) % num_experts  # m_per_expert each
    topk_ids = flat_ids.view(tokens, top_k).int().cuda()
    x = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
    input_schema = HummingInputSchema(
        a_dtype="int8", input_scale_dtype="float32", input_quant_mode="dynamic_token"
    )
    outputs = []
    for compact in (False, True):
        if compact:
            scale = alexct_iq4xs_group_bytes(alexct_iq4xs_encode_exact(scales.cuda()))
        else:
            scale = scales.to(torch.bfloat16)
        schema = HummingWeightSchema(
            b_dtype="iq4nl",
            bs_dtype="alexct_iq4xs_hdr" if compact else "bfloat16",
            weight_scale_group_size=32,
        )
        tensors = {
            "weight": codes.view(num_experts, n, -1).cuda(),
            "weight_scale": scale.view(num_experts, n, -1).cuda(),
        }
        config, tensors = prepare_and_transform_humming_tensors(
            tensors,
            shape_n=n,
            shape_k=k,
            weight_schema=schema,
            input_schema=input_schema,
            num_experts=num_experts,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            torch_dtype=torch.bfloat16,
            device="cuda",
        )
        assert (str(config.bs_dtype) == "alexct_iq4xs_hdr") == compact
        tuning = tune._get_heuristics_config(config, tokens, gemm_type="indexed")
        _, layout, sorted_ids, expert_ids, padded = generate_moe_tensors(
            topk_ids,
            num_experts,
            gemm_type="indexed",
            block_size_config=tuning["block_shape"][0],
        )
        out = humming_forward(
            config,
            x,
            tensors["weight"],
            weight_scale=tensors["weight_scale"],
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=padded,
            expert_layout=layout,
            locks=torch.zeros(4096, dtype=torch.int32, device="cuda"),
            top_k=top_k,
            compute_config={"gemm_type": "indexed"},
            tuning_config=tuning,
        )
        outputs.append(out.float().cpu())

    ref, got = outputs
    weight = _dequant(codes, scales).view(num_experts, n, k)
    inputs = x.float().cpu().repeat_interleave(top_k, 0)
    expected = torch.empty(tokens * top_k, n)
    for e in range(num_experts):
        rows_e = flat_ids == e
        expected[rows_e] = inputs[rows_e] @ weight[e].T
    tol = expected.abs().amax().item() * 2e-2
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=tol / 4)
    torch.testing.assert_close(got, expected, rtol=0, atol=tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compact_layer_scales_falls_back(dtype, monkeypatch):
    monkeypatch.setattr(
        current_platform,
        "get_device_capability",
        lambda *a, **k: DeviceCapability(8, 6),
    )
    _, headers = alexct_iq4xs_split_gguf(torch.from_numpy(_gguf_rows(4, 512, 6)))
    layer = torch.nn.Module()
    layer.weight_scale = torch.nn.Parameter(
        alexct_iq4xs_group_scales(headers).to(dtype), requires_grad=False
    )
    layer.input_size_per_partition = 512
    layer._humming_input_quant_config = {"num_bits": 8}
    assert alexct_iq4xs_compact_layer_scales(layer) == (dtype == torch.float32)
    if dtype == torch.float32:
        assert layer.weight_scale.dtype == torch.uint8
        decoded = alexct_iq4xs_group_scales(
            layer.weight_scale.data.unflatten(-1, (-1, 8))
        )
        torch.testing.assert_close(decoded, alexct_iq4xs_group_scales(headers))


def _moe_layer(num_experts: int, hidden: int, inter: int, seed: int):
    """Fake expert layer: fp32 IQ4_XS scales for w13 [E, 2I, H/32] and w2
    [E, H, I/32], as the compressed-tensors MoE method loads them."""
    from types import SimpleNamespace

    layer = torch.nn.Module()
    layer.layer_name = "model.layers.0.mlp.experts"
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden, intermediate_size_per_partition=inter
    )
    headers = {}
    for name, n, k in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
        rows = _gguf_rows(num_experts * n, k, seed)
        _, header = alexct_iq4xs_split_gguf(torch.from_numpy(rows))
        scale = alexct_iq4xs_group_scales(header).view(num_experts, n, -1)
        param = torch.nn.Parameter(scale, requires_grad=False)
        layer.register_parameter(f"{name}_weight_scale", param)
        headers[name] = header.view(num_experts, n, -1, 8)
    return layer, headers


@pytest.mark.skipif(not has_humming(), reason="needs Humming")
@pytest.mark.parametrize("input_config", [None, {"dtype": "int8"}])
def test_compact_moe_scales(input_config, monkeypatch):
    from vllm import envs
    from vllm.model_executor.layers.quantization.utils.humming.alexct_iq4xs import (
        alexct_iq4xs_compact_moe_scales,
    )

    _cuda_scalar_division(monkeypatch)
    _fake_sm86(monkeypatch)
    monkeypatch.setattr(envs, "VLLM_HUMMING_INPUT_QUANT_CONFIG", input_config)
    # TP2 shapes of Qwen4: down projection K per partition 256.
    layer, headers = _moe_layer(3, 512, 256, seed=7)
    compact = input_config is not None
    assert alexct_iq4xs_compact_moe_scales(layer) == compact
    for name, header in headers.items():
        scale = getattr(layer, f"{name}_weight_scale")
        if not compact:
            assert scale.dtype == torch.float32
            continue
        assert scale.dtype == torch.uint8
        assert scale.shape == header.shape[:-2] + (header.shape[-2] * 8,)
        torch.testing.assert_close(
            alexct_iq4xs_group_scales(scale.data.unflatten(-1, (-1, 8))),
            alexct_iq4xs_group_scales(header),
            rtol=0,
            atol=0,
        )

    # Neither sublayer changes when one cannot use headers (K = 128).
    layer, _ = _moe_layer(2, 512, 128, seed=8)
    assert not alexct_iq4xs_compact_moe_scales(layer)
    assert layer.w13_weight_scale.dtype == torch.float32


@pytest.mark.skipif(not has_humming(), reason="needs Humming")
@pytest.mark.parametrize("compact", [False, True])
def test_moe_codebook_schema_keeps_headers(compact, monkeypatch):
    """The IQ4_NL expert schema of the Humming MoE backend passes header bytes
    through unchanged (the compressed-tensors schema casts float scales)."""
    import contextlib

    from compressed_tensors.quantization import QuantizationArgs

    from vllm.model_executor.layers.fused_moe.oracle import int_wna16

    _cuda_scalar_division(monkeypatch)
    _fake_sm86(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr("vllm.envs.VLLM_HUMMING_INPUT_QUANT_CONFIG", {"dtype": "int8"})
    seen = {}
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.humming."
        "convert_to_humming_moe_kernel_format",
        lambda layer, **kwargs: seen.update(kwargs),
    )
    num_experts, hidden, inter = 2, 512, 256
    layer, headers = _moe_layer(num_experts, hidden, inter, seed=9)
    layer._alexct_iq4xs = compact
    quant = QuantizationArgs(
        num_bits=4,
        type="int",
        strategy="group",
        group_size=32,
        symmetric=True,
        observer="alexct_iq4xs",
    )
    codes = torch.zeros(num_experts, 2 * inter, hidden // 8, dtype=torch.int32)
    int_wna16.convert_to_wna16_moe_kernel_format(
        int_wna16.WNA16MoEBackend.HUMMING,
        layer,
        quant,
        codes,
        codes,
        layer.w13_weight_scale,
        layer.w2_weight_scale,
    )
    schema, tensors = seen["weight_schema"].convert_humming(
        tensors={"weight_packed": codes, "weight_scale": layer.w13_weight_scale.data},
        shape_n_stacks=[inter, inter],
        shape_k_stacks=[hidden],
        param_dtype=torch.bfloat16,
        num_experts=num_experts,
        convert_symmetric_integer=False,  # a GPU op; unrelated to scales
    )
    assert str(schema.b_dtype) == "iq4nl"
    assert (str(schema.bs_dtype) == "alexct_iq4xs_hdr") == compact
    scale = tensors["weight_scale"]
    if compact:
        assert scale.dtype == torch.uint8
        torch.testing.assert_close(
            alexct_iq4xs_group_scales(scale.unflatten(-1, (-1, 8))),
            alexct_iq4xs_group_scales(headers["w13"]),
            rtol=0,
            atol=0,
        )
    else:
        assert scale.dtype == torch.bfloat16


@pytest.mark.skipif(not has_humming(), reason="needs Humming")
def test_fit_tuning_moe_configs(monkeypatch):
    """Indexed MoE heuristics at decode-sized M per expert get whole 256-deep
    K tiles that fit SM86 shared memory, with the warp count kept."""
    from humming import dtypes
    from humming.config import GemmType, LayerConfig
    from humming.utils.smem import estimate_smem_size_layer

    from vllm.utils import _lab_humming_cache

    _fake_sm86(monkeypatch)
    _lab_humming_cache.install()
    import humming.tune as tune

    for n, k in ((512, 2048), (2048, 256), (1024, 2048), (2048, 512)):
        layer = LayerConfig(
            sm_version=86,
            a_dtype=dtypes.int8,
            b_dtype=dtypes.DataType.from_str("iq4nl"),
            c_dtype=dtypes.bfloat16,
            bs_dtype=dtypes.DataType.from_str("alexct_iq4xs_hdr"),
            shape_n=n,
            shape_k=k,
            num_experts=256,
            weight_scale_group_size=32,
            input_quant_mode="dynamic_token",
        )
        for m in (1, 2, 8, 16, 64, 512):
            cfg = tune._get_heuristics_config(layer, m, gemm_type="indexed")
            (bm, bn, bk), (wm, wn, wk) = cfg["block_shape"], cfg["warp_shape"]
            assert bk == 256 and bk % wk == 0 and wn % 32 == 0, cfg
            smem = estimate_smem_size_layer(
                layer,
                (bm, bn, bk),
                GemmType.INDEXED,
                cfg["num_stages"],
                warp_shape=(wm, wn, wk),
                output_chunk_rows=cfg.get("output_chunk_rows", 0),
            )
            assert smem * cfg.get("num_ctas_per_sm", 1) <= _Sm86.max_smem_size
