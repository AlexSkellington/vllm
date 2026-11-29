# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Humming GEMM for mixed-precision integer linear layers."""

import json
import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kInt8DynamicTokenSym,
)
from vllm.platforms import current_platform
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig

logger = init_logger(__name__)

# Per-token activation quantization requested through `act_type`.
_ACT_QUANT_KEYS = {
    torch.int8: kInt8DynamicTokenSym,
    torch.float8_e4m3fn: kFp8DynamicTokenSym,
}



def _sm86_w5a8_decode_tuning(layer_config, compute_config, device):
    # This transfers only the cache hint proven on the two AS1 MLP matrices.
    shape = (layer_config.shape_n, layer_config.shape_k)
    if (
        shape not in {(5120, 8704), (17408, 5120)}
        or layer_config.a_dtype.num_bits != 8
        or not layer_config.a_dtype.is_integer_type
        or layer_config.b_dtype.num_bits != 5
        or not layer_config.b_dtype.is_integer_type
        or layer_config.input_scale_group_size != 128
        or layer_config.weight_scale_group_size != 128
        or not current_platform.is_device_capability((8, 6))
        or os.environ.get("LAB_SM86_W5A8_STREAM_WEIGHTS", "1") == "0"
    ):
        return None

    from vllm.utils.humming import get_heuristics_config

    configs = get_heuristics_config(
        layer_config, **json.loads(compute_config), device=device
    )
    tuned = []
    for low, high, config in configs:
        if low < 8:
            tuned.append([low, min(high, 8), {**config, "evict_weights_first": True}])
        if high > 8:
            tuned.append([max(low, 8), high, config])
    logger.info_once("Alex_C.T SM86 W5A8 streamed weights enabled for %dx%d", *shape)
    return json.dumps(tuned)


class HummingLinearKernel(MPLinearKernel):
    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "Humming is only supported on CUDA"
        if not has_humming():
            return False, "Humming is not installed"
        if c.act_type.itemsize == 1 and c.act_type not in _ACT_QUANT_KEYS:
            return False, f"Activation type ({c.act_type}) not supported by Humming"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_linear_layer_to_humming_standard,
            get_humming_linear_compute_config,
            prepare_humming_linear_layer_config,
            quant_key_to_input_schema,
        )

        name_map = {"weight": self.w_q_name, "weight_scale": self.w_s_name}
        if self.w_zp_name is not None and hasattr(layer, self.w_zp_name):
            name_map["zero_point"] = self.w_zp_name
        group_size = self.config.group_size
        quant_config = {
            "quant_method": "humming",
            "dtype": "int" + str(self.config.weight_type.size_bits),
            "group_size": 0 if group_size == -1 else group_size,
            "has_zero_point": self.config.zero_points,
        }

        if getattr(layer, "_lab_codebook", None) is not None:  # lab: codebook indices, table dequant
            quant_config["dtype"] = layer._lab_codebook
        if self.config.zero_points:
            assert self.w_zp_name is not None
            name_map["zero_point"] = self.w_zp_name
            quant_config["has_zero_point"] = True

        convert_linear_layer_to_humming_standard(layer=layer, name_map=name_map)
        input_quant_config = getattr(layer, "_humming_input_quant_config", None)
        input_schema = None
        if (act_key := _ACT_QUANT_KEYS.get(self.config.act_type)) is not None:
            input_schema = quant_key_to_input_schema(act_key)
        self.layer_config = prepare_humming_linear_layer_config(
            layer,
            quant_config,
            input_quant_config=input_quant_config,
            input_schema=input_schema,
            allow_input_schema_fallback=input_quant_config is None,
        )
        self.compute_config = get_humming_linear_compute_config()
        self.tuning_config = _sm86_w5a8_decode_tuning(
            self.layer_config, self.compute_config, layer.weight.device
        )
        self.locks = create_humming_locks(layer.weight.device)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.utils.humming import (
            apply_humming_linear,
        )

        return apply_humming_linear(
            layer,
            x,
            skip_bias_add=bias is None,
            layer_config=self.layer_config,
            compute_config=self.compute_config,
            tuning_config=self.tuning_config,
            locks=self.locks,
        )
