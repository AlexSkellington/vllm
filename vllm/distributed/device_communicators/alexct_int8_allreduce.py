# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# AlexCT: INT8 tensor-parallel all-reduce for large eager messages.
# Credit: Alex_C.T (from the AS1 lab module lab_int8_allreduce.py, v1-v3,
# 2026-11-21 .. 2026-11-25; landed for the Qwen4 runtime 2026-12-14).
"""INT8 tensor-parallel all-reduce for prefill-sized, eager messages.

Each rank quantizes its partial sum (optionally companded) into INT8 codes with
one scale per GROUP elements. The payloads are exchanged, and every rank
dequantizes and adds them in the same rank order, so all ranks get bit-identical
results. At TP2 the payload goes over persistent CUDA-IPC buffers
(alexct_ipc_allgather); a NCCL all-gather transport exists for comparisons and
other TP sizes but must be asked for.

Opt-in. Every setting is read once, when this module is imported:

  ALEXCT_AR_INT8        1 turns the path on (default 0)
  ALEXCT_AR_INT8_MIN    smallest message, in elements, that uses it (default 2^20)
  ALEXCT_AR_INT8_MODE   companding: 0 linear, 1 square root (default), 2 cube root
  ALEXCT_AR_INT8_GROUP  elements per scale, a power of two from 2 to 512 (16)
  ALEXCT_AR_INT8_SCALE  fp16 (default) or fp32 scales
  ALEXCT_AR_INT8_SLICE  elements per exchanged slice (2^21)
  ALEXCT_AR_INT8_NCCL   1 allows the NCCL all-gather transport (default 0)
  ALEXCT_AR_IPC         0 never sets up the TP2 CUDA-IPC transport (default auto)
  ALEXCT_AR_IPC_MAX_MB  payload bytes per IPC slot (32)
  ALEXCT_AR_INT8_DUMP   directory: keep the inputs of the last sampled INT8
                        all-reduces as .npy files for tools/as1/alexct_ar_int8_sweep.py
  ALEXCT_AR_INT8_DUMP_MAX / _DUMP_EVERY  ring size (8) and sampling stride (7)
  ALEXCT_AR_TRACE       1 counts Python-dispatched all-reduces (debug, see
                        cuda_communicator) and logs the counts

Each ALEXCT_AR_* name falls back to the same LAB_AR_* name used by the lab
build, but the lab default (on) is not kept: unset means off.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_DTYPES = (torch.bfloat16, torch.float16)
_SCALE_DTYPES = {"fp16": torch.float16, "fp32": torch.float32}
_MODE_NAMES = {0: "linear", 1: "sqrt", 2: "cbrt"}
_ROWS_ELEMS = 512  # elements per program: R = 512 // GROUP groups


def _env(env: Mapping[str, str], name: str, default: str) -> str:
    value = env.get("ALEXCT_" + name)
    if value is None:
        value = env.get("LAB_" + name)
    return default if value is None else value.strip()


@dataclass(frozen=True)
class AlexCTInt8Config:
    enabled: bool = False
    min_numel: int = 1 << 20
    mode: int = 1
    group: int = 16
    scale: str = "fp16"
    slice_numel: int = 2 << 20
    allow_nccl: bool = False
    ipc: bool = True
    ipc_max_mb: int = 32
    dump_dir: str = ""
    dump_max: int = 8
    dump_every: int = 7
    trace: bool = False
    error: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> AlexCTInt8Config:
        trace = _env(env, "AR_TRACE", "0") not in ("", "0")
        try:
            cfg = cls(
                enabled=_env(env, "AR_INT8", "0") not in ("", "0"),
                min_numel=int(_env(env, "AR_INT8_MIN", str(1 << 20))),
                mode=int(_env(env, "AR_INT8_MODE", "1")),
                group=int(_env(env, "AR_INT8_GROUP", "16")),
                scale=_env(env, "AR_INT8_SCALE", "fp16").lower(),
                slice_numel=int(_env(env, "AR_INT8_SLICE", str(2 << 20))),
                allow_nccl=_env(env, "AR_INT8_NCCL", "0") not in ("", "0"),
                ipc=_env(env, "AR_IPC", "auto") != "0",
                ipc_max_mb=int(_env(env, "AR_IPC_MAX_MB", "32")),
                dump_dir=_env(env, "AR_INT8_DUMP", ""),
                dump_max=int(_env(env, "AR_INT8_DUMP_MAX", "8")),
                dump_every=int(_env(env, "AR_INT8_DUMP_EVERY", "7")),
                trace=trace,
            )
        except ValueError as e:
            return cls(trace=trace, error=f"bad ALEXCT_AR_* value: {e}")
        error = cfg.validate()
        if error:
            return cls(trace=trace, error=error)
        return cfg

    def validate(self) -> str:
        """Empty string when the settings are usable, else why not."""
        g = self.group
        if self.mode not in _MODE_NAMES:
            return f"ALEXCT_AR_INT8_MODE={self.mode} (use 0, 1 or 2)"
        if g < 2 or g > _ROWS_ELEMS or g & (g - 1):
            return f"ALEXCT_AR_INT8_GROUP={g} (use a power of two, 2..512)"
        if self.scale not in _SCALE_DTYPES:
            return f"ALEXCT_AR_INT8_SCALE={self.scale} (use fp16 or fp32)"
        if self.min_numel < g:
            return f"ALEXCT_AR_INT8_MIN={self.min_numel} is below the group size"
        if self.slice_numel < g:
            return f"ALEXCT_AR_INT8_SLICE={self.slice_numel} is below the group size"
        if self.ipc_max_mb < 0 or self.dump_max < 1 or self.dump_every < 1:
            return "ALEXCT_AR_IPC_MAX_MB / _DUMP_MAX / _DUMP_EVERY out of range"
        return ""

    @property
    def scale_dtype(self) -> torch.dtype:
        return _SCALE_DTYPES[self.scale]

    @property
    def scale_bytes(self) -> int:
        return 2 if self.scale == "fp16" else 4

    @property
    def bytes_per_elem(self) -> float:
        return 1.0 + self.scale_bytes / self.group

    def describe(self) -> str:
        return (
            f"mode={self.mode}({_MODE_NAMES.get(self.mode, '?')}) "
            f"group={self.group} scale={self.scale} min_numel={self.min_numel} "
            f"slice={self.slice_numel} ({self.bytes_per_elem:.3f} B/elem vs 2 bf16)"
        )


# Read once. Tests build their own configs with AlexCTInt8Config.from_env().
CONFIG = AlexCTInt8Config.from_env(os.environ)


def enabled() -> bool:
    return CONFIG.enabled


@triton.jit
def _quant_kernel(
    x_ptr, q_ptr, s_ptr, n_groups, MODE: tl.constexpr, R: tl.constexpr, G: tl.constexpr
):
    g = tl.program_id(0) * R + tl.arange(0, R)
    gm = g < n_groups
    offs = g[:, None] * G + tl.arange(0, G)[None, :]
    x = tl.load(x_ptr + offs, mask=gm[:, None], other=0.0).to(tl.float32)
    if MODE == 1:
        a = tl.sqrt(tl.abs(x))
        x = tl.where(x < 0, -a, a)
    if MODE == 2:
        a = tl.abs(x)
        c = tl.where(a > 0, tl.exp(tl.log(tl.maximum(a, 1e-30)) * (1.0 / 3.0)), 0.0)
        x = tl.where(x < 0, -c, c)
    # Quantize with the stored (rounded) scale.
    s = tl.max(tl.abs(x), axis=1).to(s_ptr.dtype.element_ty).to(tl.float32)
    inv = tl.where(s > 0, 127.0 / s, 0.0)
    q = x * inv[:, None]
    q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int32)  # round half away from zero
    q = tl.minimum(tl.maximum(q, -127), 127).to(tl.int8)
    tl.store(q_ptr + offs, q, mask=gm[:, None])
    tl.store(s_ptr + g, s.to(s_ptr.dtype.element_ty), mask=gm)


@triton.jit
def _dequant_accumulate(q, scale, acc, MODE: tl.constexpr):
    v = q * (scale * (1.0 / 127.0))[:, None]
    # Explicit contraction keeps the same op order for either transport.
    if MODE == 1:
        return tl.fma(v, tl.abs(v), acc)
    if MODE == 2:
        return tl.fma(v * v, v, acc)
    return acc + v


@triton.jit
def _dequant_sum_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    n_groups,
    q_stride,
    s_stride,
    WORLD: tl.constexpr,
    MODE: tl.constexpr,
    R: tl.constexpr,
    G: tl.constexpr,
):
    g = tl.program_id(0) * R + tl.arange(0, R)
    gm = g < n_groups
    offs = g[:, None] * G + tl.arange(0, G)[None, :]
    acc = tl.zeros((R, G), dtype=tl.float32)
    for r in tl.static_range(WORLD):  # fixed rank order on every rank
        q = tl.load(q_ptr + r * q_stride + offs, mask=gm[:, None], other=0).to(
            tl.float32
        )
        s = tl.load(s_ptr + r * s_stride + g, mask=gm, other=0.0).to(tl.float32)
        acc = _dequant_accumulate(q, s, acc, MODE)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=gm[:, None])


@triton.jit
def _dequant_sum2_kernel(
    q0_ptr,
    s0_ptr,
    q1_ptr,
    s1_ptr,
    out_ptr,
    n_groups,
    MODE: tl.constexpr,
    R: tl.constexpr,
    G: tl.constexpr,
):
    # TP2 IPC variant: payload0 from rank 0, payload1 from rank 1, the same op
    # order as _dequant_sum_kernel, so identical payloads give identical bits.
    g = tl.program_id(0) * R + tl.arange(0, R)
    gm = g < n_groups
    offs = g[:, None] * G + tl.arange(0, G)[None, :]
    q = tl.load(q0_ptr + offs, mask=gm[:, None], other=0).to(tl.float32)
    s = tl.load(s0_ptr + g, mask=gm, other=0.0).to(tl.float32)
    acc = _dequant_accumulate(q, s, tl.zeros((R, G), dtype=tl.float32), MODE)
    q = tl.load(q1_ptr + offs, mask=gm[:, None], other=0).to(tl.float32)
    s = tl.load(s1_ptr + g, mask=gm, other=0.0).to(tl.float32)
    acc = _dequant_accumulate(q, s, acc, MODE)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=gm[:, None])


class AlexCTInt8AllReduce:
    """INT8 all-reduce bound to one TP group and one transport.

    Build it with `create()`, which returns None (plus the reason) when the
    path should stay off. The communicator calls `maybe_all_reduce()` only after
    its own `numel() >= min_numel` test, so decode-sized messages pay one
    attribute load and one compare.
    """

    def __init__(
        self,
        config: AlexCTInt8Config,
        *,
        rank: int,
        world: int,
        pynccl_comm=None,
        ipc=None,
    ):
        self.config = config
        self.rank = rank
        self.world = world
        self.min_numel = config.min_numel
        self.pynccl_comm = pynccl_comm
        self.ipc = ipc
        self.transport = "ipc" if ipc is not None else "nccl"
        self._mode = config.mode
        self._group = config.group
        self._rows = max(1, _ROWS_ELEMS // config.group)
        self._scale_dtype = config.scale_dtype
        self._sb = config.scale_bytes
        g = config.group
        if ipc is not None:
            per_slot = ipc.max_payload // (g + self._sb)
            self._slice = min(config.slice_numel // g, per_slot) * g
        else:
            self._slice = config.slice_numel - config.slice_numel % g
        self._ws: dict = {}
        self._calls = 0
        self._dumped = 0

    @classmethod
    def create(
        cls,
        config: AlexCTInt8Config,
        *,
        cpu_group,
        device,
        rank: int,
        world: int,
        pynccl_comm=None,
        ipc_factory=None,
    ) -> tuple[AlexCTInt8AllReduce | None, str]:
        """Pick the transport. Every condition here is the same on all ranks of
        the group (env, world size, pynccl state), so all ranks either reach
        the collective IPC setup together or skip it together."""
        if config.error:
            return None, f"off ({config.error})"
        if not config.enabled:
            return None, "off (ALEXCT_AR_INT8 not set)"
        if world < 2:
            return None, "off (world size 1)"
        nccl_ok = pynccl_comm is not None and not pynccl_comm.disabled
        reason = ""
        if world == 2 and config.ipc:
            if ipc_factory is None:
                from .alexct_ipc_allgather import AlexCTIpcAllGather

                ipc_factory = AlexCTIpcAllGather
            ipc = ipc_factory(cpu_group, device, rank, world, config.ipc_max_mb << 20)
            if not ipc.disabled:
                if ipc.max_payload // (config.group + config.scale_bytes) < 1:
                    return None, "off (ALEXCT_AR_IPC_MAX_MB too small for one group)"
                return cls(config, rank=rank, world=world, ipc=ipc), "on"
            reason = f"IPC setup failed: {ipc.reason}"
        elif world == 2:
            reason = "ALEXCT_AR_IPC=0"
        else:
            reason = f"no IPC transport at TP{world}"
        if not config.allow_nccl:
            return None, f"off ({reason}; ALEXCT_AR_INT8_NCCL=1 allows NCCL all-gather)"
        if not nccl_ok:
            return None, f"off ({reason}; pynccl unavailable)"
        return cls(config, rank=rank, world=world, pynccl_comm=pynccl_comm), "on"

    def describe(self) -> str:
        if self.transport == "ipc":
            t = (
                f"transport=ipc (CUDA-IPC P2P, {self.ipc.max_payload >> 20} MB/slot,"
                f" canary ok, slice={self._slice})"
            )
        else:
            t = f"transport=nccl-allgather (slice={self._slice})"
        return f"{self.config.describe()} {t}"

    def applies(self, x: torch.Tensor) -> bool:
        """Size first: decode-sized messages stop at the first compare."""
        n = x.numel()
        if n < self.min_numel:
            return False
        return (
            n % self._group == 0
            and x.dtype in _DTYPES
            and x.is_cuda
            and x.is_contiguous()
            and not torch.cuda.is_current_stream_capturing()
        )

    def maybe_all_reduce(self, x: torch.Tensor) -> torch.Tensor | None:
        """All-reduce x, or None so the caller uses its normal backends. The
        None cases depend only on x's shape, dtype and the capture state,
        which every rank shares."""
        if not self.applies(x):
            return None
        if self.config.dump_dir:
            self._maybe_dump(x)
        if self.transport == "ipc":
            return self._all_reduce_ipc(x)
        return self._all_reduce_nccl(x)

    def _all_reduce_ipc(self, x: torch.Tensor) -> torch.Tensor:
        ipc = self.ipc
        n = x.numel()
        xf = x.view(-1)
        out = torch.empty_like(x)
        of = out.view(-1)
        G, R, sb, sd = self._group, self._rows, self._sb, self._scale_dtype
        sl = self._slice
        stream = ipc.order_stream()
        for start in range(0, n, sl):
            m = min(sl, n - start)
            ng = m // G
            pm = m + ng * sb
            own, peer = ipc.begin(pm)
            q = own[:m].view(torch.int8)
            sc = own[m:pm].view(sd)
            grid = (triton.cdiv(ng, R),)
            _quant_kernel[grid](
                xf[start : start + m], q, sc, ng, MODE=self._mode, R=R, G=G
            )
            ipc.publish_and_wait()
            pq, ps = peer[:m].view(torch.int8), peer[m:pm].view(sd)
            if ipc.rank == 0:
                q0, s0, q1, s1 = q, sc, pq, ps
            else:
                q0, s0, q1, s1 = pq, ps, q, sc
            _dequant_sum2_kernel[grid](
                q0, s0, q1, s1, of[start : start + m], ng, MODE=self._mode, R=R, G=G
            )
        ipc.record_consumption(stream)
        return out

    def _workspace(self, device: torch.device, pay: int) -> torch.Tensor:
        """Persistent local + gathered payloads, one per (device, stream)."""
        key = (device, torch.cuda.current_stream(device).cuda_stream, pay)
        ws = self._ws.get(key)
        if ws is None:
            ws = self._ws[key] = torch.empty(
                (self.world + 1) * pay, dtype=torch.uint8, device=device
            )
        return ws

    def _all_reduce_nccl(self, x: torch.Tensor) -> torch.Tensor:
        world = self.world
        n = x.numel()
        xf = x.view(-1)
        out = torch.empty_like(x)
        of = out.view(-1)
        G, R, sb, sd = self._group, self._rows, self._sb, self._scale_dtype
        sl = self._slice
        pay = sl + (sl // G) * sb
        ws = self._workspace(x.device, pay)
        for start in range(0, n, sl):
            m = min(sl, n - start)
            ng = m // G
            pm = m + ng * sb  # this slice: int8 values, then scales; no padding
            own = ws[:pm]
            q = own[:m].view(torch.int8)
            s = own[m:pm].view(sd)  # m % G == 0 keeps the scales aligned
            grid = (triton.cdiv(ng, R),)
            _quant_kernel[grid](
                xf[start : start + m], q, s, ng, MODE=self._mode, R=R, G=G
            )
            allbuf = ws[pay : pay + world * pm]
            self.pynccl_comm.all_gather(allbuf, own)
            a2 = allbuf.view(world, pm)
            _dequant_sum_kernel[grid](
                a2[:, :m].view(torch.int8),
                a2[:, m:pm].view(sd),
                of[start : start + m],
                ng,
                pm,
                pm // sb,
                WORLD=world,
                MODE=self._mode,
                R=R,
                G=G,
            )
        return out

    def _maybe_dump(self, x: torch.Tensor) -> None:
        """Debug: keep this rank's partial sum for every DUMP_EVERY-th INT8
        all-reduce in a ring of DUMP_MAX files. Ranks count the same calls, so
        ring slot k of rank 0 and rank 1 belong to the same all-reduce. Syncs
        the stream; never use it for speed runs."""
        cfg = self.config
        idx = self._calls
        self._calls += 1
        if idx % cfg.dump_every:
            return
        slot = self._dumped % cfg.dump_max
        self._dumped += 1
        import numpy as np

        os.makedirs(cfg.dump_dir, exist_ok=True)
        base = os.path.join(cfg.dump_dir, f"ar_r{self.rank}_s{slot:02d}")
        np.save(base + ".npy", x.detach().float().cpu().numpy())
        with open(base + ".json", "w") as f:
            json.dump({"call": idx, "shape": list(x.shape), "dtype": str(x.dtype)}, f)


# ---------------------------------------------------------------------------
# Pure torch reference of the kernels above (CPU tests, offline checks). Same
# op order in fp32; tl.sqrt / exp / log may differ in the last bit on GPU.


def reference_quantize(
    x: torch.Tensor, mode: int, group: int, scale_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    y = x.reshape(-1, group).float()
    if mode == 1:
        y = torch.sign(y) * torch.sqrt(y.abs())
    elif mode == 2:
        a = y.abs()
        c = torch.where(
            a > 0, torch.exp(torch.log(torch.clamp(a, min=1e-30)) * (1.0 / 3.0)), 0.0
        )
        y = torch.where(y < 0, -c, c)
    s = y.abs().amax(dim=1).to(scale_dtype).float()
    inv = torch.where(s > 0, 127.0 / s, torch.zeros_like(s))
    q = y * inv[:, None]
    q = torch.where(q >= 0, q + 0.5, q - 0.5).trunc()
    q = q.clamp(-127, 127).to(torch.int8)
    return q, s.to(scale_dtype)


def reference_dequant_sum(
    parts: list[tuple[torch.Tensor, torch.Tensor]], mode: int, out_dtype: torch.dtype
) -> torch.Tensor:
    acc: torch.Tensor | None = None
    for q, s in parts:
        v = q.float() * (s.float() * (1.0 / 127.0))[:, None]
        if acc is None:
            acc = torch.zeros_like(v)
        if mode == 0:
            acc = acc + v
            continue
        # tl.fma(a, b, acc) rounds once; float64 holds a * b exactly, so this
        # matches it except for rare double-rounding ties.
        a = v if mode == 1 else v * v
        b = v.abs() if mode == 1 else v
        acc = (a.double() * b.double() + acc.double()).float()
    assert acc is not None
    return acc.reshape(-1).to(out_dtype)


def reference_all_reduce(
    xs: list[torch.Tensor], config: AlexCTInt8Config
) -> torch.Tensor:
    parts = [
        reference_quantize(x.reshape(-1), config.mode, config.group, config.scale_dtype)
        for x in xs
    ]
    return reference_dequant_sum(parts, config.mode, xs[0].dtype).view(xs[0].shape)
