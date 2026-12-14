# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T: opt-in causal tail for Qwen4 MTP draft steps that reuse step 0's
QSA selection (`index_share_for_mtp_iteration`).

With index sharing, draft steps 1+ reuse step 0's top-k compressed blocks
*and* step 0's query position (`topk_positions_buffer`). Attention covers the
selected blocks plus the open group's causal tail up to that position, so
draft step k attends nothing after position P (step 0's row): not the k - 1
earlier draft tokens and not its own K/V row, although both are already in
the cache.

`VLLM_ALEXCT_MTP_SHARED_TAIL=1` keeps step 0's blocks but lets the tail run to
the draft step's own position, as far as step 0's open group reaches. Past the
end of that group the next compressed block would become "visible" without
being selected, so the position is clamped one short of the group end. Rows
with a negative (padding) position stay negative, so they attend nothing.
"""

import os

import torch

ALEXCT_MTP_SHARED_TAIL_ENV = "VLLM_ALEXCT_MTP_SHARED_TAIL"


def alexct_mtp_shared_tail_enabled() -> bool:
    """Read once at layer construction; never per call."""
    return os.environ.get(ALEXCT_MTP_SHARED_TAIL_ENV, "0").lower() in (
        "1",
        "true",
        "yes",
    )


def alexct_open_group_last_position(step0_position, compress_ratio: int):
    """Last position whose causal tail stays in step 0's open group.

    The attention kernels (see ops.qsa_indexer.qsa_selected_tokens) expand
    `(position + 1) // compress_ratio` compressed blocks and attend the tail
    after them. This is the largest position with the same block count as
    `step0_position`. Works on ints and on integer tensors.
    """
    if compress_ratio < 1:
        raise ValueError("compress_ratio must be >= 1")
    return (step0_position + 1) // compress_ratio * compress_ratio + (
        compress_ratio - 2
    )


def alexct_mtp_shared_tail_positions(
    step0_positions: torch.Tensor,
    current_positions: torch.Tensor,
    compress_ratio: int,
) -> torch.Tensor:
    """Positions for a draft step that reuses step 0's block selection.

    Returns `current` clamped to [step0, last position of step 0's open
    group]; padding rows (`current < 0`) keep their negative position.
    Contiguous int64, one entry per row, as the QSA kernels require.
    """
    step0 = step0_positions.to(torch.int64)
    current = current_positions.to(torch.int64)
    limit = alexct_open_group_last_position(step0, compress_ratio)
    # With compress_ratio == 1 the limit is step0 itself (every token is its
    # own block, so no tail can be extended).
    extended = torch.minimum(
        torch.maximum(current, step0), torch.maximum(limit, step0)
    )
    return torch.where(current < 0, current, extended).contiguous()


__all__ = [
    "ALEXCT_MTP_SHARED_TAIL_ENV",
    "alexct_mtp_shared_tail_enabled",
    "alexct_mtp_shared_tail_positions",
    "alexct_open_group_last_position",
]
