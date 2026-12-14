# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Alex_C.T: CPU tests for VLLM_ALEXCT_MTP_SHARED_TAIL (common/alexct_mtp_tail.py).

The reference below models the token set that ops.qsa_indexer.qsa_selected_tokens
gives one query row: the expanded selected blocks plus the open group's causal
tail. A draft step that reuses step 0's selection must
  1. expand exactly the blocks step 0 expanded (no unselected block appears),
  2. attend a superset of step 0's tail, never a token after its own position,
  3. reach its own position whenever that is still inside step 0's open group.
"""

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")

_PATH = (
    pathlib.Path(__file__).resolve().parents[3]
    / "vllm/models/qwen4_exp/common/alexct_mtp_tail.py"
)
_spec = importlib.util.spec_from_file_location("alexct_mtp_tail", _PATH)
tail = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tail)


def _attended(selected_blocks, position, block_topk, compress_ratio):
    """Python model of qsa_selected_tokens for one row."""
    seq_len = max(position + 1, 0)
    visible = seq_len // compress_ratio
    expanded = []
    for slot in range(min(visible, block_topk)):
        block = selected_blocks[slot]
        if block >= 0:
            expanded += [block * compress_ratio + i for i in range(compress_ratio)]
    tail_tokens = list(range(visible * compress_ratio, seq_len))
    return visible, set(expanded), set(tail_tokens)


@pytest.mark.parametrize("compress_ratio", [1, 2, 4, 8, 16])
def test_shared_tail_matches_reference(compress_ratio):
    block_topk = 4
    step0, current, expect = [], [], []
    for p0 in range(0, 6 * compress_ratio + 3):
        visible0 = (p0 + 1) // compress_ratio
        # Step 0's selection: the newest visible blocks, -1 padded.
        blocks = [b for b in range(visible0 - 1, -1, -1)][:block_topk]
        blocks += [-1] * (block_topk - len(blocks))
        _, sel0, tail0 = _attended(blocks, p0, block_topk, compress_ratio)
        for k in range(1, 6):
            step0.append(p0)
            current.append(p0 + k)
            expect.append((p0, k, blocks, sel0, tail0))
    out = tail.alexct_mtp_shared_tail_positions(
        torch.tensor(step0), torch.tensor(current), compress_ratio
    )
    assert out.dtype == torch.int64 and out.is_contiguous()
    for eff, (p0, k, blocks, sel0, tail0) in zip(out.tolist(), expect):
        visible, sel, tail_tokens = _attended(blocks, eff, block_topk, compress_ratio)
        assert visible == (p0 + 1) // compress_ratio
        assert sel == sel0
        assert tail0 <= tail_tokens
        assert p0 <= eff <= p0 + k
        if (p0 + k + 1) // compress_ratio == (p0 + 1) // compress_ratio:
            assert eff == p0 + k  # still inside the open group: exact causal tail
        else:
            assert eff == tail.alexct_open_group_last_position(p0, compress_ratio) or (
                compress_ratio == 1 and eff == p0
            )


def test_padding_rows_stay_inert():
    out = tail.alexct_mtp_shared_tail_positions(
        torch.tensor([5, 7]), torch.tensor([-1, 9]), 8
    )
    assert out.tolist() == [-1, 9]


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv(tail.ALEXCT_MTP_SHARED_TAIL_ENV, raising=False)
    assert not tail.alexct_mtp_shared_tail_enabled()
    monkeypatch.setenv(tail.ALEXCT_MTP_SHARED_TAIL_ENV, "1")
    assert tail.alexct_mtp_shared_tail_enabled()
