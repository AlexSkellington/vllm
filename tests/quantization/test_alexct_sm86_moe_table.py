# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the opt-in SM86 MoE schedule table (no GPU, no Humming)."""

import json
from types import SimpleNamespace

import pytest

from vllm.utils import _lab_humming_sm86 as sm86


def _layer(**changes):
    fields = dict(
        a_dtype="int8",
        b_dtype="iq4nl",
        c_dtype="bfloat16",
        shape_n=1024,
        shape_k=2048,
        num_experts=256,
        input_scale_group_size=0,
        weight_scale_group_size=32,
    )
    return SimpleNamespace(**(fields | changes))


def _table(tmp_path, entries, version=1, sm_count=82):
    path = tmp_path / "table.json"
    path.write_text(
        json.dumps({"version": version, "sm_count": sm_count, "entries": entries})
    )
    return str(path)


def _entry(lo, hi, **override):
    key = sm86.moe_table_key(_layer(), "indexed")
    return key | {"min_shape_m": lo, "max_shape_m": hi, "override": override}


def test_no_path_means_stock():
    assert sm86.load_moe_table(None) == []
    assert sm86.load_moe_table("") == []


def test_lookup_by_range_and_key(tmp_path):
    entries = sm86.load_moe_table(
        _table(
            tmp_path,
            [
                _entry(0, 8, block_shape=[16, 64, 128], num_stages=4, bogus=1),
                _entry(8, 16, use_stream_k=False),
            ],
        )
    )
    key = sm86.moe_table_key(_layer(), "indexed")
    first = sm86.lookup_moe_override(entries, key, 8, 82)
    assert first == {"block_shape": (16, 64, 128), "num_stages": 4}
    assert sm86.lookup_moe_override(entries, key, 9, 82) == {"use_stream_k": False}
    assert sm86.lookup_moe_override(entries, key, 17, 82) is None
    # another dtype, shape or device keeps the stock schedule
    other = sm86.moe_table_key(_layer(b_dtype="uint4"), "indexed")
    assert sm86.lookup_moe_override(entries, other, 8, 82) is None
    other = sm86.moe_table_key(_layer(shape_n=2048, shape_k=512), "indexed")
    assert sm86.lookup_moe_override(entries, other, 8, 82) is None
    assert sm86.lookup_moe_override(entries, key, 8, 84) is None


def test_rejects_unknown_version(tmp_path):
    with pytest.raises(ValueError):
        sm86.load_moe_table(_table(tmp_path, [], version=2))
