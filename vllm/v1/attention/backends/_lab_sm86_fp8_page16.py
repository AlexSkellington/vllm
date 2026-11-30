# SPDX-License-Identifier: Apache-2.0
"""AS1's optional SM86 FlashInfer FP8 page-address specialization."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)
PINNED_FLASHINFER = "0.7.2.post1"
PAGE16_LIBRARY = Path(sys.prefix) / "share/vllm-lab/sm86-fp8-page16.so"


@cache
def install() -> None:
    """Intercept the pinned FA2 module only when this release ships the kernel."""
    if not PAGE16_LIBRARY.is_file():
        return

    import flashinfer
    from flashinfer import prefill
    import tvm_ffi

    if flashinfer.__version__ != PINNED_FLASHINFER:
        logger.warning("AS1 FP8 page16 requires FlashInfer %s", PINNED_FLASHINFER)
        return

    original = prefill._gen_batch_prefill_primary_module

    @cache
    def load_specialization():
        return tvm_ffi.load_module(str(PAGE16_LIBRARY))

    def wrap(stock):
        def paged_run(*args):
            queries, key_cache, value_cache, query_indptr = args[3:7]
            mask, layout = args[12:14]
            if (
                mask != 1
                or layout != 1
                or queries.shape[0] < 1024
                or query_indptr.numel() != 2
                or key_cache.shape[1:] != (2, 16, 256)
                or key_cache.shape[0] == 0
                or key_cache.shape != value_cache.shape
                or key_cache.stride() != value_cache.stride()
                or key_cache.stride()[1:] != (8192, 512, 1)
                or key_cache.stride(0) < 16384
                or (key_cache.shape[0] - 1) * key_cache.stride(0) + 16383 >= 2**32
            ):
                return stock.paged_run(*args)

            logger.info_once("Alex_C.T SM86 FP8 page16 active")
            return load_specialization().paged_run(*args)

        return SimpleNamespace(
            plan=stock.plan,
            ragged_run=stock.ragged_run,
            paged_run=paged_run,
            workspace_size=getattr(stock, "workspace_size", None),
        )

    def generate(backend, *args):
        spec = original(backend, *args)
        if (backend, *args) != (
            "fa2",
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.bfloat16,
            torch.int32,
            256,
            256,
            0,
            False,
            False,
            False,
        ):
            return spec
        properties = torch.cuda.get_device_properties()
        if (properties.major, properties.minor, properties.multi_processor_count) != (
            8, 6, 82
        ):
            return spec
        return SimpleNamespace(build_and_load=lambda: wrap(spec.build_and_load()))

    prefill._gen_batch_prefill_primary_module = generate
