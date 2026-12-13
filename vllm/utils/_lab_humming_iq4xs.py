# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T (2026-12-13) Humming hooks for IQ4_XS header scales.

Weight scale dtype "alexct_iq4xs_hdr" (C++ AlexCT_Iq4xsHdrType in
lab_humming_include/humming/datatype/dtypes.cuh) stores the group scales of a
layer as the 8-byte llama.cpp IQ4_XS super-block headers, one header byte per
32-weight group (group g holds byte g % 8), so the scale tensor is a uint8
[N, K / 32] like any 8-bit group scale and Humming's loaders, padding and
permutations apply unchanged. The S2R loader overlay gathers each super-block's
rows and the mainloop overlay decodes d * (ls - 32) exactly. This needs INT8
MMA with float group scales and K tiles of whole super-blocks (256).
"""

import dataclasses
import functools
import math

IQ4XS_SCALE_DTYPE = "alexct_iq4xs_hdr"
IQ4XS_BLOCK_K = 256


def is_iq4xs_scale(dtype) -> bool:
    return dtype is not None and str(dtype).lower() == IQ4XS_SCALE_DTYPE


def fit_tuning(
    layer_config, config: dict, gemm_type, max_smem: int, sm_count: int
) -> dict:
    """Widen a K tile to whole 256-weight super-blocks (same warp count), then
    shrink the tile (CTAs per SM, stages, N, M in that order) until it fits
    shared memory. Halving N splits K across more warps instead, which keeps
    the warp count and avoids register spills of 256-deep warp tiles."""
    from humming.utils.smem import estimate_smem_size_layer

    bm, bn, bk = config["block_shape"]
    wm, wn, wk = config["warp_shape"]
    if bk % IQ4XS_BLOCK_K == 0:
        return config
    wk *= IQ4XS_BLOCK_K // bk
    bk = IQ4XS_BLOCK_K
    ctas = old_ctas = config.get("num_ctas_per_sm", 1)
    stages = config.get("num_stages", 2)
    n_split = 1

    def smem() -> int:
        return estimate_smem_size_layer(
            layer_config,
            (bm, bn, bk),
            gemm_type,
            stages,
            warp_shape=(wm, wn, wk),
            output_chunk_rows=config.get("output_chunk_rows", 0),
        )

    while smem() * ctas > max_smem:
        if ctas > 1:
            ctas -= 1
        elif stages > 2:
            stages -= 1
        elif bn > 64 and bn // 2 >= 32:
            bn //= 2
            wn = min(wn, bn)
            wk = wk // 2 if wk > 64 else wk
            n_split *= 2
        elif bm > 16:
            bm //= 2
            wm = min(wm, bm)
        else:
            raise ValueError("no IQ4_XS K tile of 256 fits shared memory")
    config = config | {
        "block_shape": (bm, bn, bk),
        "warp_shape": (wm, wn, wk),
        "num_stages": stages,
        "num_ctas_per_sm": ctas,
    }
    if not config.get("use_stream_k", True) and config.get("num_sms"):
        grown = config["num_sms"] * n_split * old_ctas
        config["num_sms"] = min(sm_count, math.ceil(grown / ctas))
    return config


def install() -> None:
    import humming.dtypes as hd
    import humming.tune as tune
    import torch
    from humming.config import GemmType
    from humming.config import config as hcfg
    from humming.device import current_device
    from humming.schema.humming import HummingWeightSchema

    if getattr(hd, "alexct_iq4xs_hdr", None) is not None:
        return

    @dataclasses.dataclass(kw_only=True, repr=False)
    class AlexCTIq4xsHdr(hd.IntegerType):
        __hash__ = hd.DataType.__hash__

        def to_str(self):
            return IQ4XS_SCALE_DTYPE

        def to_cpp_str(self):
            return "AlexCT_Iq4xsHdrType"

        def id(self):
            return int(3 * 1e7 + 8 * 1e4 + 6)

    hdr = AlexCTIq4xsHdr(is_signed=False, num_bits=8)
    hd.alexct_iq4xs_hdr = hdr
    hd.torch_dtype_map[hdr] = torch.uint8
    for cls in (hd.DataType, hd.IntegerType):
        orig = cls.__dict__["from_str"].__func__

        def from_str(c, s, _orig=orig):
            if isinstance(s, str) and s.lower() == IQ4XS_SCALE_DTYPE:
                return hdr
            return _orig(c, s)

        cls.from_str = classmethod(from_str)

    orig_attrs = HummingWeightSchema.get_tensors_attrs

    @functools.wraps(orig_attrs)
    def get_tensors_attrs(self, *args, **kwargs):
        attrs = orig_attrs(self, *args, **kwargs)
        if is_iq4xs_scale(self.bs_dtype) and "weight_scale" in attrs:
            attrs["weight_scale"]["dtype"] = torch.uint8
        return attrs

    HummingWeightSchema.get_tensors_attrs = get_tensors_attrs

    # The headers decode to float scales: never the int16 weight-scale path.
    orig_post_init = hcfg.LayerConfig.__post_init__

    def __post_init__(self, _orig=orig_post_init):
        if is_iq4xs_scale(self.bs_dtype) and self.use_int_weight_scale is None:
            self.use_int_weight_scale = False
        _orig(self)

    hcfg.LayerConfig.__post_init__ = __post_init__

    orig_tuning = tune._get_heuristics_config

    @functools.wraps(orig_tuning)
    def _get_heuristics_config(layer_config, *args, **kwargs):
        result = orig_tuning(layer_config, *args, **kwargs)
        if not is_iq4xs_scale(layer_config.bs_dtype):
            return result
        names = ("shape_m", "use_f16_accum", "use_batch_invariant")
        names += ("use_m_major_input_scale", "gemm_type", "device_index")
        bound = dict(zip(names, args)) | kwargs
        gemm_type = GemmType(bound.get("gemm_type") or "dense")
        device_index = bound.get("device_index", 0)
        heuristics = tune.get_heuristics_class(device=device_index)
        fit = functools.partial(
            fit_tuning,
            layer_config,
            gemm_type=gemm_type,
            max_smem=heuristics.max_smem_size or current_device.max_smem_size,
            sm_count=current_device.sm_count,
        )
        if isinstance(result, dict):
            return fit(result)
        return [[lo, hi, fit(cfg)] for lo, hi, cfg in result]

    tune._get_heuristics_config = _get_heuristics_config
