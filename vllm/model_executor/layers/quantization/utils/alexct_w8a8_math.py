# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T: SmoothQuant W8A8 math for Ampere int8 tensor cores (torch only).

Kept free of vLLM imports so the offline tools and the CPU tests load this
file by path. The runtime (`quantization/alexct_w8a8.py`) and the calibration
tools (`tools/alexct_quant/w8a8.py`) both use it, so the smoothing factors,
weight codes and activation codes are computed by one implementation.

SmoothQuant (Xiao et al. 2022), per input channel j of a linear y = x W^T:
    s_j = max|X_j|^alpha / max|W_j|^(1 - alpha)
    y   = (x / s) (W * s)^T
W * s is quantized once per output row to int8 (symmetric RTN); x / s is
quantized per token to int8 at run time. Dividing by s happens inside the
per-token quantization kernel, so no runtime op is added (see
`alexct_smooth_quant.py`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import torch

INT8_MAX = 127
CALIB_FORMAT = "alexct_w8a8_calib_v1"
AMAX_SUFFIX = ".act_amax"

# ---------------------------------------------------------------------------
# Module groups (regexes on vLLM layer prefixes). Model-agnostic where the
# names are shared (Qwen3/3.5/3.6/3.8/4 attention, GDN, shared expert, dense
# MLP, Qwen3-VL vision tower); Qwen4-only groups (QSA indexer, PLE) simply
# match nothing on other models.
# ---------------------------------------------------------------------------
GROUPS: dict[str, str] = {
    # QSA / full attention fused q(+gate)/k/v projection; with a fused QSA
    # indexer this GEMM also holds the indexer Q/K rows.
    "qsa_qkv": r"\.self_attn\.(qkv_proj|indexer\.index_qk_proj)$",
    # Unfused QSA indexer Q/K (only exists when it is not fused into qkv_proj).
    "qsa_indexer": r"\.self_attn\.indexer\.index_qk_proj$",
    "qsa_o": r"\.self_attn\.o_proj$",
    "gdn_in": r"\.linear_attn\.in_proj_qkvz$",
    "gdn_out": r"\.linear_attn\.out_proj$",
    "shared_gate_up": r"\.shared_expert\.gate_up_proj$",
    "shared_down": r"\.shared_expert\.down_proj$",
    "ple": r"\.ple\.kv_proj$",
    # Dense models (Qwen3.8): the decoder MLP itself.
    "dense_mlp": r"\.mlp\.(gate_up_proj|down_proj)$",
    "vision_attn": r"(^|\.)visual\.blocks\.\d+\.attn\.(qkv|proj)$",
    "vision_mlp": r"(^|\.)visual\.blocks\.\d+\.mlp\.linear_fc[12]$",
    "vision_merger": (
        r"(^|\.)visual\.(merger|deepstack_merger_list\.\d+)\.linear_fc[12]$"
    ),
    # MTP draft-only projections.
    "mtp_fc": r"(^|\.)mtp\.fc_(embedding|hidden)$",
}
# Aliases expand to several groups.
ALIASES: dict[str, list[str]] = {
    "attn": ["qsa_qkv", "qsa_o", "gdn_in", "gdn_out"],
    "qsa": ["qsa_qkv", "qsa_o"],
    "gdn": ["gdn_in", "gdn_out"],
    "shared": ["shared_gate_up", "shared_down"],
    "vision": ["vision_attn", "vision_mlp", "vision_merger"],
    "all": [
        "qsa_qkv",
        "qsa_o",
        "gdn_in",
        "gdn_out",
        "shared_gate_up",
        "shared_down",
        "ple",
        "dense_mlp",
        "vision_attn",
        "vision_mlp",
        "vision_merger",
    ],
}
# Never converted, whatever the groups say: tiny or numerically special GEMMs
# that other kernels read as BF16 (router, gates, HC mixers, GDN b/a).
NEVER = re.compile(
    r"(\.mlp\.gate$|shared_expert_gate$|in_proj_ba$|in_proj_[ab]$|"
    r"hyper_connection|lm_head$|embed_tokens$)"
)
_MTP = re.compile(r"(^|\.)mtp\.")
_LAYER = re.compile(r"\.layers\.(\d+)\.")


def _parse_ranges(spec: str) -> list[tuple[int, int]]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.append((int(lo), int(hi) if hi else int(lo)))
    return out


def _parse_alpha(spec: str) -> tuple[float, dict[str, float]]:
    """Parse `0.5` or `0.5,ple=0.8,vision=0.6` into (default, {group: alpha})."""
    default, per = 0.5, {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            for g in ALIASES.get(k.strip(), [k.strip()]):
                per[g] = float(v)
        else:
            default = float(part)
    return default, per


@dataclass
class W8A8Selection:
    """Which linear layers run W8A8, from `VLLM_ALEXCT_W8A8*` settings.

    groups: comma list of group names / aliases, `-name` removes
    (`all,-ple`). mtp: include layers of the MTP draft. layers: decoder
    layer index ranges (`0-19,30`); prefixes without `.layers.N.` (vision,
    MTP fc) are not filtered by it. regex / exclude: extra include / exclude
    regexes on the prefix (model-agnostic escape hatch).
    """

    groups: set[str] = field(default_factory=set)
    mtp: bool = False
    layers: list[tuple[int, int]] | None = None
    regex: str | None = None
    exclude: str | None = None
    alpha: float = 0.5
    alpha_per_group: dict[str, float] = field(default_factory=dict)
    removed: set[str] = field(default_factory=set)

    @classmethod
    def from_strings(
        cls,
        groups: str,
        layers: str = "",
        regex: str = "",
        exclude: str = "",
        alpha: str = "",
    ) -> W8A8Selection:
        chosen: set[str] = set()
        removed: set[str] = set()
        mtp = False
        for tok in (groups or "").split(","):
            tok = tok.strip().lower()
            if not tok or tok in ("0", "off", "none", "false"):
                continue
            if tok in ("1", "on", "true"):
                tok = "all"
            neg = tok.startswith("-")
            name = tok.lstrip("-+")
            if name == "mtp":
                mtp = not neg
                continue
            names = ALIASES.get(name, [name])
            for n in names:
                if n not in GROUPS:
                    raise ValueError(
                        f"VLLM_ALEXCT_W8A8: unknown group {n!r}; known: "
                        f"{sorted(GROUPS) + sorted(ALIASES) + ['mtp']}"
                    )
                if neg:
                    chosen.discard(n)
                    removed.add(n)
                else:
                    chosen.add(n)
                    removed.discard(n)
        default, per = _parse_alpha(alpha)
        return cls(
            groups=chosen,
            mtp=mtp,
            layers=_parse_ranges(layers) if layers else None,
            regex=regex or None,
            exclude=exclude or None,
            alpha=default,
            alpha_per_group=per,
            removed=removed,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.groups) or self.regex is not None

    def group_of(self, prefix: str) -> str | None:
        """The enabled group a prefix belongs to (None = stays as it is)."""
        if NEVER.search(prefix):
            return None
        if self.exclude and re.search(self.exclude, prefix):
            return None
        if _MTP.search(prefix) and not self.mtp:
            return None
        if self.layers is not None and (m := _LAYER.search(prefix)) is not None:
            idx = int(m.group(1))
            if not any(lo <= idx <= hi for lo, hi in self.layers):
                return None
        # "-name" wins over a wider enabled group (all,-qsa_indexer keeps the
        # unfused indexer in BF16 although qsa_qkv's regex covers it).
        for name in self.removed:
            if re.search(GROUPS[name], prefix):
                return None
        for name in sorted(self.groups):
            if re.search(GROUPS[name], prefix):
                return name
        if self.regex and re.search(self.regex, prefix):
            return "regex"
        return None

    def alpha_for(self, group: str | None) -> float:
        if group is not None and group in self.alpha_per_group:
            return self.alpha_per_group[group]
        return self.alpha


def selection_from_env(environ) -> W8A8Selection:
    return W8A8Selection.from_strings(
        environ.get("VLLM_ALEXCT_W8A8", ""),
        layers=environ.get("VLLM_ALEXCT_W8A8_LAYERS", ""),
        regex=environ.get("VLLM_ALEXCT_W8A8_REGEX", ""),
        exclude=environ.get("VLLM_ALEXCT_W8A8_EXCLUDE", ""),
        alpha=environ.get("VLLM_ALEXCT_W8A8_ALPHA", ""),
    )


# ---------------------------------------------------------------------------
# Smoothing factors and quantization
# ---------------------------------------------------------------------------
def smoothing_factors(
    act_amax: torch.Tensor,
    weight: torch.Tensor,
    alpha: float,
    *,
    min_scale: float = 1e-5,
    max_scale: float = 1e5,
) -> torch.Tensor:
    """Smoothing factors s [K] fp32 for weight [N, K] and activation max [K].

    Channels with no activation (amax 0, e.g. never-used vision positions)
    or an all-zero weight column keep s = 1.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    a = act_amax.detach().to(torch.float32).flatten()
    w = weight.detach().abs().amax(dim=0).to(torch.float32)
    if a.numel() != w.numel():
        raise ValueError(f"act_amax has {a.numel()} channels, weight {w.numel()}")
    ok = (a > 0) & (w > 0) & torch.isfinite(a) & torch.isfinite(w)
    s = torch.ones_like(a)
    s[ok] = a[ok].pow(alpha) / w[ok].pow(1.0 - alpha)
    return s.clamp_(min_scale, max_scale)


def quantize_rows_int8(
    weight: torch.Tensor,
    smooth: torch.Tensor | None = None,
    scale_dtype: torch.dtype = torch.float32,
    chunk_rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-row int8 RTN of `weight * smooth`.

    weight [N, K] (any float dtype), smooth [K] or None. Returns codes int8
    [N, K] and scale [N, 1] in `scale_dtype`; codes are rounded against the
    stored scale, so codes * scale is exactly what the kernel dequantizes.
    Rounding is half-to-even (torch.round), -128 unused.
    """
    n, k = weight.shape
    codes = torch.empty((n, k), dtype=torch.int8, device=weight.device)
    scale = torch.empty((n, 1), dtype=scale_dtype, device=weight.device)
    tiny = torch.finfo(scale_dtype).tiny
    for start in range(0, n, chunk_rows):
        rows = slice(start, start + chunk_rows)
        w = weight[rows].to(torch.float32)
        if smooth is not None:
            w = w * smooth.to(device=w.device, dtype=torch.float32)[None, :]
        sc = (w.abs().amax(dim=1, keepdim=True) / INT8_MAX).clamp(min=tiny)
        sc = sc.to(scale_dtype)
        q = torch.round(w / sc.to(torch.float32)).clamp_(-INT8_MAX, INT8_MAX)
        codes[rows] = q.to(torch.int8)
        scale[rows] = sc
    return codes, scale


def smooth_quant_int8_ref(
    x: torch.Tensor, inv_smooth: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric int8 of x * inv_smooth (reference of the kernel).

    x [M, K], inv_smooth [K] fp32 or None. Returns codes int8 [M, K] and
    scales fp32 [M, 1] with x * inv_smooth ~= codes * scales. Same
    arithmetic as the Triton kernel: fp32 product, amax, codes =
    rint(xs * 127 / amax) (exact division), scale = amax * (1/127).
    """
    xs = x.to(torch.float32)
    if inv_smooth is not None:
        xs = xs * inv_smooth.to(device=x.device, dtype=torch.float32)[None, :]
    amax = xs.abs().amax(dim=-1, keepdim=True)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    q = torch.round((xs * float(INT8_MAX)) / safe).clamp_(-INT8_MAX, INT8_MAX)
    return q.to(torch.int8), amax * (1.0 / INT8_MAX)


def int8_gemm_ref(
    a_codes: torch.Tensor,
    a_scale: torch.Tensor,
    w_codes: torch.Tensor,
    w_scale: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact int32-accumulate reference: (a_codes @ w_codes^T) * a_s * w_s."""
    acc = a_codes.to(torch.int64) @ w_codes.to(torch.int64).t()
    out = acc.to(torch.float64) * a_scale.to(torch.float64)
    out = out * w_scale.to(torch.float64).reshape(1, -1)
    if bias is not None:
        out = out + bias.to(torch.float64)
    return out.to(out_dtype)


def w8a8_linear_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    act_amax: torch.Tensor | None,
    alpha: float,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """End-to-end reference of one W8A8 linear (smoothing off if no amax)."""
    smooth = None if act_amax is None else smoothing_factors(act_amax, weight, alpha)
    w_codes, w_scale = quantize_rows_int8(weight, smooth)
    inv = None if smooth is None else smooth.reciprocal()
    a_codes, a_scale = smooth_quant_int8_ref(x.reshape(-1, x.shape[-1]), inv)
    out = int8_gemm_ref(a_codes, a_scale, w_codes, w_scale, x.dtype, bias)
    return out.view(*x.shape[:-1], -1)


def shard_amax(
    act_amax: torch.Tensor, input_size: int, k_local: int, tp_rank: int
) -> torch.Tensor:
    """The slice of a full-K activation max a TP rank's layer reads.

    Column-parallel and replicated layers read all K; a row-parallel layer
    reads [tp_rank * k_local, (tp_rank + 1) * k_local).
    """
    if act_amax.numel() != input_size:
        raise ValueError(
            f"calibration has {act_amax.numel()} input channels, layer {input_size}"
        )
    if k_local == input_size:
        return act_amax
    start = tp_rank * k_local
    return act_amax[start : start + k_local]


def update_amax(buf: torch.Tensor, x: torch.Tensor, tp_rank: int) -> int:
    """Max-accumulate |x| per input channel into a full-K buffer in place.

    x [..., K_local]; a row-parallel rank (K_local < K) owns the slice
    [tp_rank * K_local, (tp_rank + 1) * K_local). Returns the token count.
    """
    x2 = x.reshape(-1, x.shape[-1])
    a = x2.abs().amax(dim=0).to(torch.float32)
    k_local = a.numel()
    start = 0 if k_local == buf.numel() else tp_rank * k_local
    seg = buf[start : start + k_local]
    torch.maximum(seg, a, out=seg)
    return x2.shape[0]


# ---------------------------------------------------------------------------
# Calibration files: safetensors, one fp32 [K_full] tensor per layer prefix
# named "<prefix>.act_amax", metadata {"format", "tokens", ...}.
# ---------------------------------------------------------------------------
def merge_amax(parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Elementwise max of several {prefix: amax} dicts (TP ranks, runs)."""
    out: dict[str, torch.Tensor] = {}
    for part in parts:
        for name, t in part.items():
            t = t.detach().to(torch.float32).cpu()
            if name in out:
                if out[name].shape != t.shape:
                    raise ValueError(
                        f"{name}: shape {tuple(t.shape)} != {tuple(out[name].shape)}"
                    )
                out[name] = torch.maximum(out[name], t)
            else:
                out[name] = t.clone()
    return out


def save_calib(path: str, amax: dict[str, torch.Tensor], **meta) -> None:
    from safetensors.torch import save_file

    tensors = {f"{k}{AMAX_SUFFIX}": v.contiguous() for k, v in sorted(amax.items())}
    metadata = {"format": CALIB_FORMAT}
    metadata.update({k: json.dumps(v) for k, v in meta.items()})
    save_file(tensors, path, metadata=metadata)


def load_calib(path: str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    from safetensors import safe_open

    out = {}
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != CALIB_FORMAT:
            raise ValueError(f"{path}: not an {CALIB_FORMAT} file (metadata {meta})")
        for key in f.keys():  # noqa: SIM118 (safe_open has no __iter__)
            if key.endswith(AMAX_SUFFIX):
                out[key[: -len(AMAX_SUFFIX)]] = f.get_tensor(key).to(torch.float32)
    return out, meta


def lookup_amax(calib: dict[str, torch.Tensor], prefix: str) -> torch.Tensor | None:
    """Find a layer's amax; tolerates a different top-level wrapper name
    (e.g. calibrated as `model.layers...`, served as
    `language_model.model.layers...`) by matching the longest suffix."""
    if prefix in calib:
        return calib[prefix]
    best = None
    for name, t in calib.items():
        suffix = prefix.endswith("." + name) or name.endswith("." + prefix)
        if suffix and (best is None or len(name) > len(best[0])):
            best = (name, t)
    return None if best is None else best[1]


def outlier_report(amax: torch.Tensor) -> dict[str, float]:
    """How hard a layer's input is for per-token int8 (max / median channel)."""
    a = amax.to(torch.float32)
    nz = a[a > 0]
    if nz.numel() == 0:
        return {"max": 0.0, "median": 0.0, "ratio": 0.0, "zero_channels": a.numel()}
    med = float(nz.median())
    return {
        "max": float(a.max()),
        "median": med,
        "ratio": float(a.max()) / med if med > 0 else float("inf"),
        "zero_channels": int((a == 0).sum()),
    }
