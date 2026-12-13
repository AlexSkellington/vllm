# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in NVTX / record_function markers for per-step decode profiles.

Both switches are read once at import and cost nothing when unset.

``VLLM_LAB_NVTX_PHASES=1``
    The GPU model runner wraps the target forward, the sampler and the
    speculative drafter of every step in ranges named ``lab:forward``,
    ``lab:sample`` and ``lab:draft``. The ranges are host-side only, so they
    are safe with FULL and piecewise CUDA graphs: a profiler attributes each
    kernel to the range that holds the API call that launched it (for a graph
    replay, the ``cudaGraphLaunch``).

``VLLM_LAB_NVTX_MODULES=1``
    Adds a range ``lab:mod:<path>|<Class>`` around every ``nn.Module`` forward
    of the target and draft models, with layer indices folded to ``*``
    (``model.layers.*.mlp.experts|FusedMoE``). Forward hooks would break
    torch.compile graphs, so this is only installed when the model runs eager
    (``--enforce-eager``); otherwise it logs a warning and does nothing.
    ``tools/as1/profile_decode.py --label-modules`` runs such an eager pass and
    carries the labels over to the graph run.

The markers are written as NVTX ranges (seen by Nsight Systems) and, while a
torch profiler is running, as ``record_function`` scopes (seen in its trace).
"""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Iterator

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

PHASES_ENABLED = os.environ.get("VLLM_LAB_NVTX_PHASES", "0") not in ("", "0")
MODULES_ENABLED = os.environ.get("VLLM_LAB_NVTX_MODULES", "0") not in ("", "0")

PHASE_PREFIX = "lab:"
MODULE_PREFIX = "lab:mod:"

_LAYER_INDEX = re.compile(r"\.\d+(?=\.|$)")


def _torch_profiler_active() -> bool:
    try:
        return torch.autograd.profiler._is_profiler_enabled  # type: ignore[attr-defined]
    except AttributeError:  # pragma: no cover - older torch
        return False


_open_records: list = []


def push(name: str) -> None:
    """Open a ``lab:<name>`` range when VLLM_LAB_NVTX_PHASES is set."""
    if PHASES_ENABLED:
        _push(PHASE_PREFIX + name)


def pop(name: str) -> None:
    """Close the range opened by ``push(name)``."""
    if PHASES_ENABLED:
        _pop()


def _push(label: str) -> None:
    torch.cuda.nvtx.range_push(label)
    record = None
    if _torch_profiler_active():
        record = torch.profiler.record_function(label)
        record.__enter__()
    _open_records.append(record)


def _pop() -> None:
    record = _open_records.pop() if _open_records else None
    if record is not None:
        record.__exit__(None, None, None)
    torch.cuda.nvtx.range_pop()


@contextlib.contextmanager
def phase(name: str) -> Iterator[None]:
    """``lab:<name>`` range around a block; a no-op when disabled."""
    push(name)
    try:
        yield
    finally:
        pop(name)


def module_label(path: str, module: torch.nn.Module) -> str:
    """Stable label for one module: layer indices folded, class appended."""
    return f"{_LAYER_INDEX.sub('.*', path)}|{type(module).__name__}"


def install_module_ranges(
    model: torch.nn.Module | None, *, eager: bool, root: str = ""
) -> int:
    """Wrap every submodule forward of ``model`` in a ``lab:mod:`` range.

    Returns how many modules were hooked. Does nothing unless
    VLLM_LAB_NVTX_MODULES is set, and refuses compiled (non-eager) models.
    """
    if not MODULES_ENABLED or model is None:
        return 0
    if not eager:
        logger.warning(
            "VLLM_LAB_NVTX_MODULES needs --enforce-eager (module hooks would "
            "break torch.compile graphs); module ranges are not installed."
        )
        return 0
    if getattr(model, "_lab_nvtx_modules_installed", False):
        return 0

    def _pre(label: str):
        def hook(_module, _args):
            _push(label)

        return hook

    def _post(_module, _args, _out):
        _pop()

    count = 0
    for path, module in model.named_modules():
        full = f"{root}.{path}" if root and path else (root or path or "model")
        label = MODULE_PREFIX + module_label(full, module)
        module.register_forward_pre_hook(_pre(label))
        module.register_forward_hook(_post, always_call=True)
        count += 1
    model._lab_nvtx_modules_installed = True  # noqa: SLF001
    logger.info("VLLM_LAB_NVTX_MODULES: NVTX ranges on %d modules", count)
    return count
