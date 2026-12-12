# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lab switches for the Triton/FLA gated-delta-net prefill path.

Model agnostic: every GDN layer built on `QwenGatedDeltaNetAttention`
(Qwen3-Next, Qwen3.5, Qwen4, Olmo hybrid, ...) reads the same switches.

- `VLLM_GDN_INDEXED_PREFILL` (alias `LAB_SM86_GDN_INDEXED_PREFILL`):
  read each sequence's initial state straight from the state cache instead of
  gathering it first. `auto` (default) = on for SM86, the behaviour already
  running on alexct/qwen4-sm86; `1` = on for any CUDA GPU; `0` = off.
- `VLLM_GDN_INDEXED_PREFILL_MAX_TOKENS`: largest prefill batch (tokens) that
  takes the indexed path. Default 64, as on qwen4-sm86. Raising it extends the
  saving to longer prefills (the indexed load costs the same at any length).
- `VLLM_GDN_INDEXED_FINAL_STATE=1`: on the indexed path, write each final
  state straight back into its cache row from the chunk kernel instead of
  returning it and running scatter_states. Default off.
- `VLLM_GDN_PREFILL_INPLACE_OUT=1`: on the standard Triton/FLA prefill path,
  let chunk_fwd_o write straight into the layer output (as the AITER backend
  already does) instead of returning a fresh tensor that is then copied, plus
  a torch.cat when decodes are peeled. Default off.
"""

import os
from dataclasses import dataclass

from vllm.platforms import current_platform


def _env(name: str, *aliases: str, default: str) -> str:
    for key in (name, *aliases):
        value = os.environ.get(key)
        if value is not None:
            return value.strip().lower()
    return default


def _flag(name: str) -> bool:
    return _env(name, default="0") in ("1", "true", "on")


@dataclass(frozen=True)
class GDNPrefillOptions:
    indexed_prefill: bool
    indexed_prefill_max_tokens: int
    indexed_final_state: bool
    inplace_prefill_out: bool

    @classmethod
    def from_env(cls, prefill_backend: str) -> "GDNPrefillOptions":
        triton = prefill_backend == "triton" and current_platform.is_cuda()
        mode = _env(
            "VLLM_GDN_INDEXED_PREFILL",
            "LAB_SM86_GDN_INDEXED_PREFILL",
            default="auto",
        )
        if mode in ("1", "true", "on"):
            indexed = triton
        elif mode in ("0", "false", "off"):
            indexed = False
        else:
            indexed = triton and current_platform.is_device_capability((8, 6))
        max_tokens = int(
            _env("VLLM_GDN_INDEXED_PREFILL_MAX_TOKENS", default="64") or 64
        )
        return cls(
            indexed_prefill=indexed,
            indexed_prefill_max_tokens=max_tokens,
            indexed_final_state=indexed and _flag("VLLM_GDN_INDEXED_FINAL_STATE"),
            inplace_prefill_out=triton and _flag("VLLM_GDN_PREFILL_INPLACE_OUT"),
        )
