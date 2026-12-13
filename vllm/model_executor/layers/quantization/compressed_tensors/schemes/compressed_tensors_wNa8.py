# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight N-bit INT scheme with INT8 activation quant via Humming.

Handles compressed-tensors pack-quantized INT weight checkpoints (2-8 bit)
with INT8 symmetric dynamic per-token/per-group input activation
quantization. Supports both symmetric and asymmetric weight quantization.
Static, per-tensor, and asymmetric activation quantization are not supported.
"""

import math
from collections.abc import Callable
from fractions import Fraction

import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

from vllm.distributed.utils import verify_group_size_divides_partition
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    HummingLinearKernel,
    MPLinearLayerConfig,
    choose_mp_linear_kernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsScheme,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (  # noqa: E501
    LAB_CODEBOOK_TYPES,
    WNA16_SUPPORTED_TYPES_MAP,
    WNA16_ZP_SUPPORTED_TYPES_MAP,
)
from vllm.model_executor.layers.quantization.utils.humming.alexct_iq4xs import (
    alexct_iq4xs_compact_enabled,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_repeat_scales_on_all_ranks,
)
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    PackedColumnParameter,
    PackedvLLMParameter,
)

logger = init_logger(__name__)

__all__ = ["CompressedTensorsWNA8Int"]


class CompressedTensorsWNA8Int(CompressedTensorsScheme):
    activation_bits = 8
    _kernel_backends_being_used: set[str] = set()

    def __init__(
        self,
        num_bits: int,
        strategy: str,
        group_size: int | None = None,
        symmetric: bool = True,
        input_quant: QuantizationArgs | None = None,
        layer_name: str | None = None,
        quant_format: str = "pack-quantized",
        codebook: str | None = None,
        activation_codebook: bool = False,
        iq4xs_scales: bool = False,
    ):
        scheme_name = f"WNA{self.activation_bits}Int"
        self.num_bits = num_bits
        self.pack_factor = Fraction(32, num_bits)
        self.strategy = strategy
        self.group_size = -1 if group_size is None else group_size
        self.symmetric = symmetric
        self.input_quant = input_quant
        self.layer_name = layer_name
        self.quant_format = quant_format
        self.codebook = codebook
        self.activation_codebook = activation_codebook
        # Alex_C.T: keep IQ4_XS scales exact (fp32) so the kernel can use their
        # 4.25-bit super-block headers (VLLM_ALEXCT_IQ4XS=compact).
        self.iq4xs_scales = (
            iq4xs_scales and self.group_size == 32 and alexct_iq4xs_compact_enabled()
        )
        self.widen_activation = self.activation_bits == 4 and (
            self.activation_codebook
            or codebook is not None
            or num_bits > 4
            or (num_bits == 4 and not symmetric)
            or 0 < self.group_size < 64
            or (input_quant is not None and 0 < (input_quant.group_size or 0) < 64)
        )

        if codebook is not None and (
            codebook not in ("iq4nl", "alexct_bin1")
            or num_bits != LAB_CODEBOOK_TYPES[codebook].size_bits
            or not symmetric
            or input_quant is None
        ):
            raise ValueError(f"Unsupported {codebook} codebook weights")

        if codebook is None and num_bits not in WNA16_SUPPORTED_TYPES_MAP:
            raise ValueError(
                f"Unsupported num_bits = {num_bits} for {scheme_name}; "
                f"supported = {sorted(WNA16_SUPPORTED_TYPES_MAP)}"
            )

        if not self.symmetric and num_bits not in WNA16_ZP_SUPPORTED_TYPES_MAP:
            raise ValueError(
                f"Asymmetric quantization not supported for "
                f"num_bits = {num_bits}. Supported: "
                f"{list(WNA16_ZP_SUPPORTED_TYPES_MAP)}"
            )

        self.quant_type = (
            LAB_CODEBOOK_TYPES[codebook]
            if codebook is not None
            else WNA16_ZP_SUPPORTED_TYPES_MAP[num_bits]
            if not self.symmetric
            else WNA16_SUPPORTED_TYPES_MAP[num_bits]
        )

        if input_quant is not None:
            mma_bits = 8 if self.widen_activation else self.activation_bits
            if (
                input_quant.type != QuantizationType.INT
                or input_quant.num_bits != self.activation_bits
                or (self.activation_codebook and self.activation_bits != 4)
                or num_bits > mma_bits
                or (num_bits == mma_bits and not symmetric)
            ):
                raise ValueError(
                    f"Unsupported integer W{num_bits}A{self.activation_bits} "
                    "weight and activation quantization combination."
                )
            if not input_quant.symmetric:
                raise ValueError(
                    f"{scheme_name} requires symmetric activation quantization, "
                    f"got symmetric={input_quant.symmetric}"
                )
            if not input_quant.dynamic:
                raise ValueError(
                    f"{scheme_name} requires dynamic activation quantization, "
                    f"got dynamic={input_quant.dynamic}"
                )
            if input_quant.strategy not in (
                QuantizationStrategy.TOKEN.value,
                QuantizationStrategy.GROUP.value,
            ):
                raise ValueError(
                    f"{scheme_name} requires per-token or per-group activation "
                    f"quantization, got strategy={input_quant.strategy}"
                )

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    def _build_input_quant_config(self) -> dict | None:
        """Build the config dict that BaseInputSchema.from_config expects."""
        if self.input_quant is None:
            return None
        iq = self.input_quant
        type_val = iq.type.value if hasattr(iq.type, "value") else iq.type
        strategy_val = (
            iq.strategy.value if hasattr(iq.strategy, "value") else iq.strategy
        )
        return {
            "num_bits": 8 if self.widen_activation else iq.num_bits,
            "type": type_val,
            "strategy": strategy_val,
            "symmetric": iq.symmetric,
            "dynamic": iq.dynamic,
            "group_size": iq.group_size or 0,
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
        }

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_size: int,
        input_size: int,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.output_partition_sizes = output_partition_sizes
        layer.params_dtype = params_dtype

        mp_config = MPLinearLayerConfig(
            full_weight_shape=(input_size, output_size),
            partition_weight_shape=(
                input_size_per_partition,
                output_size_per_partition,
            ),
            weight_type=self.quant_type,
            act_type=params_dtype,
            group_size=self.group_size,
            zero_points=not self.symmetric,
        )

        input_quant_config = self._build_input_quant_config()
        kernel_type = choose_mp_linear_kernel(
            mp_config,
            required_kernel=HummingLinearKernel if input_quant_config else None,
        )
        activation = "nl" if self.activation_codebook else self.activation_bits
        signature = f"{kernel_type.__name__} W{self.num_bits}A{activation}"
        if self.codebook:
            signature += f" ({self.codebook} weight codebook)"
        if signature not in self._kernel_backends_being_used:
            logger.info("Using %s for packed integer linear layers", signature)
            self._kernel_backends_being_used.add(signature)
        if input_quant_config is not None:
            layer._humming_input_quant_config = input_quant_config
        if self.widen_activation:
            layer._lab_humming_activation = (
                "iq4nl" if self.activation_codebook else "int4"
            )
        if self.codebook is not None:
            layer._lab_codebook = self.codebook
        if self.iq4xs_scales:
            layer._alexct_iq4xs = True

        # --- weight parameters ---
        group_size = self.group_size if self.group_size != -1 else input_size
        row_parallel = input_size != input_size_per_partition
        partition_scales = not marlin_repeat_scales_on_all_ranks(
            self.group_size, row_parallel
        )
        scales_and_zp_size = input_size // group_size
        if partition_scales:
            verify_group_size_divides_partition(
                input_size_per_partition, group_size, self.layer_name
            )
            scales_and_zp_size = input_size_per_partition // group_size

        packed_input_dim = math.ceil(input_size_per_partition * self.num_bits / 32)
        layer.register_parameter(
            "weight_packed",
            PackedvLLMParameter(
                input_dim=1,
                output_dim=0,
                packed_factor=self.pack_factor,
                packed_dim=1,
                weight_loader=weight_loader,
                data=torch.empty(
                    output_size_per_partition,
                    packed_input_dim,
                    dtype=torch.int32,
                ),
            ),
        )

        scale_data = torch.empty(
            output_size_per_partition,
            scales_and_zp_size,
            dtype=torch.float32 if self.iq4xs_scales else params_dtype,
        )
        if partition_scales:
            weight_scale = GroupQuantScaleParameter(
                data=scale_data,
                output_dim=0,
                input_dim=1,
                weight_loader=weight_loader,
            )
        else:
            weight_scale = ChannelQuantScaleParameter(
                data=scale_data,
                output_dim=0,
                weight_loader=weight_loader,
            )
        layer.register_parameter("weight_scale", weight_scale)

        if not self.symmetric:
            packed_output_dim = math.ceil(
                output_size_per_partition * self.num_bits / 32
            )
            zeros_data = torch.zeros(
                packed_output_dim,
                scales_and_zp_size,
                dtype=torch.int32,
            )
            if not partition_scales:
                qzeros = PackedColumnParameter(
                    output_dim=0,
                    packed_dim=0,
                    packed_factor=self.pack_factor,
                    weight_loader=weight_loader,
                    data=zeros_data,
                )
            else:
                qzeros = PackedvLLMParameter(
                    input_dim=1,
                    output_dim=0,
                    packed_dim=0,
                    packed_factor=self.pack_factor,
                    weight_loader=weight_loader,
                    data=zeros_data,
                )
            layer.register_parameter("weight_zero_point", qzeros)

        layer.register_parameter(
            "weight_shape",
            BasevLLMParameter(
                data=torch.empty(2, dtype=torch.int64),
                weight_loader=weight_loader,
            ),
        )

        self.kernel = kernel_type(
            mp_config,
            w_q_param_name="weight_packed",
            w_s_param_name="weight_scale",
            w_zp_param_name="weight_zero_point",
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.kernel.process_weights_after_loading(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.kernel.apply_weights(layer, x, bias)
