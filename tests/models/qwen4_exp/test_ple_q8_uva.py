# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The UVA Q8_0 PLE kernel must match the CPU dequantization bit for bit."""

import pytest
import torch

from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_uva_available(),
    reason="needs a CUDA GPU with UVA",
)


def _cpu_reference(packed, ids, start, end, dim):
    # Same steps as Qwen4ExpPLEQ8HostEmbedding._gather_host_rows.
    unowned = (ids < start) | (ids >= end)
    local = (ids - start).masked_fill(unowned, 0)
    blocks = packed.index_select(0, local).view(ids.numel(), dim // 32, 34)
    scale = blocks[..., :2].contiguous().view(torch.float16).float()
    values = blocks[..., 2:].view(torch.int8).float().mul_(scale)
    values.masked_fill_(unowned[:, None, None], 0)
    return values.view(ids.numel(), dim).to(torch.bfloat16)


@pytest.mark.parametrize("num_ids", [1, 4, 37, 4096])
def test_q8_uva_lookup_matches_cpu(num_ids: int) -> None:
    from vllm.models.qwen4_exp.nvidia.ngram_embedding import _lookup_q8_0_ple_kernel

    torch.manual_seed(0)
    dim, rows, start = 128, 2048, 10_000
    packed = torch.randint(0, 256, (rows, 136), dtype=torch.uint8)
    scales = (torch.randn(rows, 4) * 0.02).half().view(torch.uint8).view(rows, 4, 2)
    packed.view(rows, 4, 34)[..., :2] = scales
    packed = packed.pin_memory()
    # Include IDs owned by the other ETP rank on both sides.
    ids = torch.randint(start - 500, start + rows + 500, (num_ids,), dtype=torch.long)

    output = torch.full(
        (num_ids, dim), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    _lookup_q8_0_ple_kernel[(num_ids,)](
        get_accelerator_view_from_cpu_tensor(packed),
        ids.cuda(),
        output,
        start,
        start + rows,
        EMBED_DIM=dim,
        ROW_BYTES=136,
        num_warps=1,
    )
    expected = _cpu_reference(packed, ids, start, start + rows, dim)
    assert torch.equal(output.cpu().view(torch.int16), expected.view(torch.int16))
