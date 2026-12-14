# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T: opt-in SmoothQuant W8A8 for BF16 linear layers (Ampere int8 MMA).

Off unless VLLM_ALEXCT_W8A8 (or VLLM_ALEXCT_W8A8_CALIB) is set. Works on any
linear layer whose quant method would be `UnquantizedLinearMethod`: a BF16
checkpoint, or the modules a compressed-tensors checkpoint lists in `ignore`
(Qwen4 CT builds keep attention/GDN/QSA, shared expert, PLE and the vision
tower in BF16). Routed experts, already-quantized layers and the never-list
(router, gates, HC mixers, GDN b/a, lm_head) are left alone.

At load, each selected layer's BF16 weight W [N, K] becomes
    s     = smoothing factors from the calibration file (or none)
    codes = int8 per-output-row RTN of W * s,  scale [N, 1]
and the BF16 copy is freed. At run time one kernel quantizes x * (1/s) per
token to int8 (`alexct_smooth_quant.py`) and an int8 GEMM consumes it:
Humming W8A8 (default when installed, the same kernel a compressed-tensors
W8A8 int checkpoint uses through CompressedTensorsWNA8Int) or CUTLASS
scaled_mm. Weights never stay 8-bit with BF16 activations (no W8A16).

Settings (environment, read once per process):
  VLLM_ALEXCT_W8A8          groups to convert, e.g. `all`, `attn,shared`,
                            `all,-ple`, `all,mtp` (see alexct_w8a8_math.GROUPS)
  VLLM_ALEXCT_W8A8_CALIB_FILE  calibration file (act max per input channel);
                            without it, or for a layer it lacks, no smoothing
  VLLM_ALEXCT_W8A8_ALPHA    migration strength, `0.5` or `0.5,ple=0.8`
  VLLM_ALEXCT_W8A8_LAYERS   decoder layer ranges, `0-19,30` (KLD bisect)
  VLLM_ALEXCT_W8A8_REGEX / _EXCLUDE  extra include / exclude regex on prefixes
  VLLM_ALEXCT_W8A8_BACKEND  humming | cutlass | torch (torch = reference, slow)
  VLLM_ALEXCT_W8A8_CALIB=1  calibration mode: no conversion; the candidate
                            layers record per-channel input max (eager only),
                            collected by `tools/alexct_quant/w8a8.py calibrate`
"""

from __future__ import annotations

import functools
import os
from collections import defaultdict

import torch
from torch.nn import Parameter

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization.utils.alexct_smooth_quant import (
    alexct_smooth_quant_int8,
)
from vllm.model_executor.layers.quantization.utils.alexct_w8a8_math import (
    W8A8Selection,
    int8_gemm_ref,
    load_calib,
    lookup_amax,
    quantize_rows_int8,
    selection_from_env,
    shard_amax,
    smoothing_factors,
    update_amax,
)
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import set_weight_attrs

logger = init_logger(__name__)

_STATS: dict[str, dict[str, int]] = defaultdict(
    lambda: {"layers": 0, "smoothed": 0, "bf16_bytes": 0, "int8_bytes": 0}
)


def env_requested() -> bool:
    """Cheap check used by LinearBase before importing this module."""
    return bool(os.environ.get("VLLM_ALEXCT_W8A8")) or calib_mode()


def calib_mode() -> bool:
    return os.environ.get("VLLM_ALEXCT_W8A8_CALIB", "") == "1"


@functools.cache
def _selection() -> W8A8Selection:
    sel = selection_from_env(os.environ)
    if sel.enabled:
        logger.info(
            "Alex_C.T W8A8: groups=%s mtp=%s layers=%s alpha=%s%s backend=%s calib=%s",
            ",".join(sorted(sel.groups)) or "-",
            sel.mtp,
            os.environ.get("VLLM_ALEXCT_W8A8_LAYERS", "all") or "all",
            sel.alpha,
            "" if not sel.alpha_per_group else f" {sel.alpha_per_group}",
            _backend(),
            os.environ.get("VLLM_ALEXCT_W8A8_CALIB_FILE", "none") or "none",
        )
    return sel


@functools.cache
def _calib_selection() -> W8A8Selection:
    # Record every candidate (incl. MTP) so one file serves every bisect step.
    return W8A8Selection.from_strings(
        "all,mtp", regex=os.environ.get("VLLM_ALEXCT_W8A8_REGEX", "")
    )


@functools.cache
def _calib_table() -> dict[str, torch.Tensor]:
    path = os.environ.get("VLLM_ALEXCT_W8A8_CALIB_FILE", "")
    if not path:
        return {}
    table, meta = load_calib(path)
    logger.info(
        "Alex_C.T W8A8: %d calibrated layers from %s (%s)", len(table), path, meta
    )
    return table


@functools.cache
def _backend() -> str:
    backend = os.environ.get("VLLM_ALEXCT_W8A8_BACKEND", "").strip().lower()
    if backend:
        if backend not in ("humming", "cutlass", "torch"):
            raise ValueError(f"VLLM_ALEXCT_W8A8_BACKEND={backend!r}")
        return backend
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import has_humming

    if not current_platform.is_cuda():
        return "torch"
    return "humming" if has_humming() else "cutlass"


def maybe_alexct_w8a8_method(layer, method, prefix: str):
    """Swap a BF16 linear's method for W8A8 (or the calibration recorder)."""
    if type(method) is not UnquantizedLinearMethod:
        return method
    if calib_mode():
        if _calib_selection().group_of(prefix) is not None:
            return AlexCTW8A8CalibLinearMethod()
        return method
    sel = _selection()
    if not sel.enabled:
        return method
    group = sel.group_of(prefix)
    if group is None:
        return method
    return AlexCTW8A8LinearMethod(prefix, group, sel.alpha_for(group))


def _create_bf16_weight(
    layer: torch.nn.Module,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    params_dtype: torch.dtype,
    extra_weight_attrs: dict,
) -> None:
    weight_loader = extra_weight_attrs.pop("weight_loader")
    weight = ModelWeightParameter(
        data=torch.empty(
            sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype
        ),
        input_dim=1,
        output_dim=0,
        weight_loader=weight_loader,
    )
    layer.register_parameter("weight", weight)
    set_weight_attrs(weight, extra_weight_attrs)


@register_weight_loader_v2_supported_method
class AlexCTW8A8LinearMethod(LinearMethodBase):
    """BF16 weights in, int8 weights + per-token int8 activations out."""

    def __init__(self, prefix: str, group: str, alpha: float) -> None:
        self.prefix = prefix
        self.group = group
        self.alpha = alpha
        self.backend = _backend()
        self.kernel = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        _create_bf16_weight(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            extra_weight_attrs,
        )

    @torch.no_grad()
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_alexct_w8a8_done", False):
            return
        weight = layer.weight.data
        n, k_local = weight.shape
        input_size = int(layer.input_size)
        tp_rank = int(getattr(layer, "tp_rank", 0))

        smooth = None
        amax = lookup_amax(_calib_table(), self.prefix)
        if amax is not None:
            amax = shard_amax(amax, input_size, k_local, tp_rank).to(weight.device)
            smooth = smoothing_factors(amax, weight, self.alpha)
        elif _calib_table():
            logger.warning_once(
                "Alex_C.T W8A8: no calibration for %s (and maybe others of group "
                "%s); quantizing it without smoothing",
                self.prefix,
                self.group,
            )

        scale_dtype = layer.params_dtype if self.backend == "humming" else torch.float32
        codes, scale = quantize_rows_int8(weight, smooth, scale_dtype)
        bf16_bytes = weight.numel() * weight.element_size()
        del layer._parameters["weight"]
        del weight

        if smooth is not None:
            layer.register_buffer(
                "_alexct_smooth_inv", smooth.reciprocal().contiguous(), persistent=False
            )
        else:
            layer._alexct_smooth_inv = None

        if self.backend == "humming":
            self._setup_humming(layer, codes, scale)
        elif self.backend == "cutlass":
            # CUTLASS wants B column-major [K, N]: the transpose of row-major codes.
            layer.weight = Parameter(codes.t(), requires_grad=False)
            layer.weight_scale = Parameter(scale.to(torch.float32), requires_grad=False)
        else:
            layer.weight = Parameter(codes, requires_grad=False)
            layer.weight_scale = Parameter(scale.to(torch.float32), requires_grad=False)

        stats = _STATS[self.group]
        stats["layers"] += 1
        stats["smoothed"] += smooth is not None
        stats["bf16_bytes"] += bf16_bytes
        stats["int8_bytes"] += n * k_local + scale.numel() * scale.element_size()
        if stats["layers"] == 1:
            logger.info(
                "Alex_C.T W8A8 %s: first layer %s [%d x %d] on %s, smoothing %s",
                self.group,
                self.prefix,
                n,
                k_local,
                self.backend,
                "on" if smooth is not None else "off",
            )
        layer._alexct_w8a8_done = True

    def _setup_humming(
        self, layer: torch.nn.Module, codes: torch.Tensor, scale: torch.Tensor
    ) -> None:
        from vllm.model_executor.kernels.linear import (
            HummingLinearKernel,
            MPLinearLayerConfig,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            pack_quantized_values_into_int32,
        )
        from vllm.scalar_type import scalar_types

        n, k_local = codes.shape
        wtype = scalar_types.uint8b128
        packed = pack_quantized_values_into_int32(
            codes.to(torch.int32) + wtype.bias, wtype, packed_dim=1
        )
        del codes
        weight_packed = Parameter(packed, requires_grad=False)
        set_weight_attrs(
            weight_packed,
            {"input_dim": 1, "output_dim": 0, "packed_dim": 1, "packed_factor": 4},
        )
        weight_scale = Parameter(scale.contiguous(), requires_grad=False)
        set_weight_attrs(weight_scale, {"output_dim": 0})
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        if not hasattr(layer, "input_size_per_partition"):
            layer.input_size_per_partition = k_local
        # Same activation schema CompressedTensorsWNA8Int builds for a
        # compressed-tensors W8A8 int checkpoint: int8, per token, dynamic.
        layer._humming_input_quant_config = {
            "num_bits": 8,
            "type": "int",
            "strategy": "token",
            "symmetric": True,
            "dynamic": True,
            "group_size": 0,
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
        }
        config = MPLinearLayerConfig(
            full_weight_shape=(int(layer.input_size), int(layer.output_size)),
            partition_weight_shape=(k_local, n),
            weight_type=wtype,
            act_type=layer.params_dtype,
            group_size=-1,
            zero_points=False,
        )
        ok, why = HummingLinearKernel.can_implement(config)
        if not ok:
            raise RuntimeError(f"Alex_C.T W8A8: Humming can't run {self.prefix}: {why}")
        self.kernel = HummingLinearKernel(
            config,
            w_q_param_name="weight_packed",
            w_s_param_name="weight_scale",
            w_zp_param_name=None,
        )
        self.kernel.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.backend == "humming":
            # apply_humming_linear quantizes x * (1/s) itself when the layer
            # has _alexct_smooth_inv, else Humming's own per-token quant runs.
            return self.kernel.apply_weights(layer, x, bias)
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        codes, scales = alexct_smooth_quant_int8(x2, layer._alexct_smooth_inv)
        if self.backend == "cutlass":
            from vllm import _custom_ops as ops

            out = ops.cutlass_scaled_mm(
                codes,
                layer.weight,
                scale_a=scales,
                scale_b=layer.weight_scale,
                out_dtype=x.dtype,
                bias=bias,
            )
        else:
            out = int8_gemm_ref(
                codes, scales, layer.weight, layer.weight_scale, x.dtype, bias
            )
        return out.view(*shape[:-1], out.shape[-1])


@register_weight_loader_v2_supported_method
class AlexCTW8A8CalibLinearMethod(UnquantizedLinearMethod):
    """BF16 linear that records max |x| per input channel (eager only)."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        # Full-K buffer: a row-parallel rank fills its slice, the collector
        # max-merges the ranks.
        layer.register_buffer(
            "_alexct_calib_amax",
            torch.zeros(input_size, dtype=torch.float32),
            persistent=False,
        )
        layer.register_buffer(
            "_alexct_calib_tokens", torch.zeros((), dtype=torch.int64), persistent=False
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(x, torch.Tensor) and x.numel() > 0:
            record_input_amax(layer, x)
        return super().apply(layer, x, bias)


@torch.no_grad()
def record_input_amax(layer: torch.nn.Module, x: torch.Tensor) -> None:
    tokens = update_amax(layer._alexct_calib_amax, x, int(layer.tp_rank))
    layer._alexct_calib_tokens += tokens


def _iter_calib_layers(worker):
    model = worker.get_model() if hasattr(worker, "get_model") else worker
    for module in model.modules():
        if isinstance(
            getattr(module, "quant_method", None), AlexCTW8A8CalibLinearMethod
        ):
            yield module


def alexct_w8a8_calib_reset(worker) -> int:
    """collective_rpc target: zero every recorder (drops profiling runs)."""
    n = 0
    for layer in _iter_calib_layers(worker):
        layer._alexct_calib_amax.zero_()
        layer._alexct_calib_tokens.zero_()
        n += 1
    return n


def alexct_w8a8_calib_collect(worker) -> dict:
    """collective_rpc target: {prefix: (amax cpu fp32 [K], tokens)}."""
    out = {}
    for layer in _iter_calib_layers(worker):
        out[layer.prefix] = (
            layer._alexct_calib_amax.detach().cpu().clone(),
            int(layer._alexct_calib_tokens.item()),
        )
    return out


def alexct_w8a8_summary(worker=None) -> dict:
    """collective_rpc target (or plain call): converted layers per group."""
    return {k: dict(v) for k, v in _STATS.items()}
