# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA split sizing for the shared IQ4_NL KV codec."""

import os

from vllm.v1.attention.ops.iq4_nl_kv import store_iq4_nl_kv_cache

IQ4_NL_PREFILL_SPLITS = 2
IQ4_NL_MAX_DECODE_SPLITS = 32
# Sweep knob: cap decode splits below the workspace bound (8/16/32).
IQ4_NL_DECODE_SPLITS_CAP = min(
    IQ4_NL_MAX_DECODE_SPLITS,
    max(1, int(os.environ.get("VLLM_QSA_IQ4_NL_DECODE_SPLITS", "32"))),
)


def iq4_nl_split_workspace_bytes(
    max_prefill_tokens: int, max_decode_tokens: int, num_heads: int, head_size: int
) -> int:
    """Upper bound for FP32 partial outputs and log-sum-exp values."""
    rows = max(
        IQ4_NL_PREFILL_SPLITS * max_prefill_tokens,
        IQ4_NL_MAX_DECODE_SPLITS * max_decode_tokens,
    )
    return rows * num_heads * (head_size + 1) * 4


qsa_store_iq4_nl_cache = store_iq4_nl_kv_cache
