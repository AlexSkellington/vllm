# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The QSA indexer prefill-logits launch falls back to a smaller tile when
the GB300-tuned one does not fit the GPU's shared memory (SM86: 101376 bytes
per block). CPU only: the kernel is replaced by a fake that raises Triton's
OutOfResources the way a real launch does before running anything."""

import pytest
import torch

import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as qsa_indexer

SM86_LIMIT = 101376


class _FakeKernel:
    """Needs `bytes_per_tile_row * TILE_R + key_bytes * STAGES` of smem."""

    def __init__(self, bytes_per_tile_row: int, key_bytes: int):
        self.bytes_per_tile_row = bytes_per_tile_row
        self.key_bytes = key_bytes
        self.launches: list[tuple] = []

    def __getitem__(self, grid):
        def launch(*args, TILE_R, STAGES, num_warps, **kwargs):
            need = self.bytes_per_tile_row * TILE_R + self.key_bytes * STAGES
            if need > SM86_LIMIT:
                raise qsa_indexer._OutOfResources(need, SM86_LIMIT, "shared memory")
            self.launches.append((grid, TILE_R, STAGES, num_warps))

        return launch


def _call(dtype=torch.bfloat16, rows=1094, heads=4, head_dim=128):
    q = torch.zeros(rows, heads, head_dim, dtype=dtype)
    k_cache = torch.zeros(64, 24, 1, head_dim, dtype=dtype)
    page_table = torch.zeros(2, 32, dtype=torch.int32)
    query_start_loc = torch.tensor([0, 1030, rows], dtype=torch.int32)
    visible = torch.zeros(rows, dtype=torch.int32)
    workspace = torch.empty(rows * 768, dtype=torch.float32)
    return qsa_indexer._prefill_logits(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible,
        workspace,
        max_query_len=1030,
        logits_width=768,
        query_offset=0,
        num_queries=rows,
    )


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.setattr(qsa_indexer, "_prefill_config_index", {})


def test_gb300_tile_kept_when_it_fits(monkeypatch):
    fake = _FakeKernel(bytes_per_tile_row=512, key_bytes=16384)
    monkeypatch.setattr(qsa_indexer, "_qsa_mqa_paged_prefill_kernel", fake)
    _call()
    assert [launch[1:] for launch in fake.launches] == [(64, 2, 4)]
    assert qsa_indexer._prefill_config_index == {}


def test_falls_back_and_remembers_the_tile(monkeypatch):
    # The SM86 failure on AS1: the bf16 64-row tile asked for 151552 bytes.
    fake = _FakeKernel(bytes_per_tile_row=2048, key_bytes=4096)
    monkeypatch.setattr(qsa_indexer, "_qsa_mqa_paged_prefill_kernel", fake)
    _call()
    assert [launch[1:] for launch in fake.launches] == [(32, 2, 4)]
    grid = fake.launches[0][0]
    assert grid[1] == -(-1030 // 32)
    # The next call starts at the remembered tile.
    _call()
    assert [launch[1:] for launch in fake.launches] == [(32, 2, 4)] * 2
    assert list(qsa_indexer._prefill_config_index.values()) == [1]


def test_raises_when_nothing_fits(monkeypatch):
    fake = _FakeKernel(bytes_per_tile_row=1 << 20, key_bytes=0)
    monkeypatch.setattr(qsa_indexer, "_qsa_mqa_paged_prefill_kernel", fake)
    with pytest.raises(qsa_indexer._OutOfResources):
        _call()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_real_kernel_fits_this_gpu(monkeypatch):
    """Compile and launch the real kernel at the bf16 test shape on this GPU."""
    monkeypatch.setattr(qsa_indexer, "_prefill_config_index", {})
    torch.manual_seed(0)
    rows, heads, head_dim = 1094, 4, 128
    q = torch.randn(rows, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    k_cache = torch.randn(1460, 24, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    page_table = torch.arange(1460, device="cuda", dtype=torch.int32).view(1, -1)
    page_table = torch.cat([page_table, page_table.flip(1)])
    query_start_loc = torch.tensor([0, 1030, rows], device="cuda", dtype=torch.int32)
    visible = torch.full((rows,), 512, device="cuda", dtype=torch.int32)
    width = 1024
    workspace = torch.empty(rows * width, device="cuda", dtype=torch.float32)
    logits = qsa_indexer._prefill_logits(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible,
        workspace,
        max_query_len=1030,
        logits_width=width,
        query_offset=0,
        num_queries=rows,
    )
    # Row 0 of request 0 against its first 512 columns.
    keys = k_cache[page_table[0].long()].view(-1, head_dim)[:512].float()
    expected = torch.relu(q[0].float() @ keys.T).sum(0)
    torch.testing.assert_close(logits[0, :512], expected, rtol=2e-2, atol=2e-2)
