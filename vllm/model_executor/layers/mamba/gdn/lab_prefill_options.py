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
  takes the indexed path. Default 64, as on qwen4-sm86.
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


@dataclass(frozen=True)
class GDNPrefillOptions:
    indexed_prefill: bool
    indexed_prefill_max_tokens: int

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
        )
