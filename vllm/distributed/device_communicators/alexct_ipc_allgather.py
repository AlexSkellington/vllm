# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# AlexCT: TP2 CUDA-IPC payload exchange for the INT8 all-reduce.
# Credit: Alex_C.T (from the AS1 lab module lab_ipc_allgather.py, 2026-11-25,
# with the acquire-load wait fix of 2026-12-13).
"""CUDA-IPC payload all-gather for the AlexCT INT8 all-reduce (TP2 only).

Why not NCCL: the NCCL all-gather the lab INT8 all-reduce used first deadlocked
on prefill-sized mixed prefill+decode steps (AS1, 2026-11-23). This module moves
the INT8 payload over plain P2P: CUDA-IPC-mapped persistent buffers plus a
device-side release/acquire flag.

Eager only: the INT8 path is never taken under graph capture. Setup (one gloo
object exchange of torch CUDA-IPC handles, then a canary round trip that is the
P2P check) runs at worker init, and both ranks must pass it before either uses
the exchange.

Protocol (one message in flight per rank, two round-robin slots, slot = seq & 1):
  1. quantize the slice payload into own_buf[slot]
  2. publish: atomic_xchg(own_flag, seq, release, sys)
  3. wait:    poll peer_flag with ld.acquire.sys until >= seq
  4. dequantize-sum payload0 + payload1 in fixed rank order into out
The u64 sequence number is monotonic, so the two slots cannot alias (no ABA).
A rank reuses slot s at seq n + 2 only after its wait at seq n + 1 saw the peer
publish n + 1, which the peer's stream issues after it finished reading slot s.

Env (read once at import of alexct_int8_allreduce): ALEXCT_AR_IPC (0 = never
set up), ALEXCT_AR_IPC_MAX_MB (payload bytes per slot, default 32; VRAM cost is
about 2 x this per GPU). The LAB_AR_* names are accepted as fallbacks.
"""

import time

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

FLAG_BYTES = 8
CANARY_TIMEOUT_S = 30.0


@triton.jit
def _publish_kernel(flag_ptr, seq):
    tl.atomic_xchg(flag_ptr, seq, sem="release", scope="sys")


@triton.jit
def _load_acquire_sys(flag_ptr):
    return tl.inline_asm_elementwise(
        "ld.acquire.sys.global.u64 $0, [$1];",
        "=l,l",
        [flag_ptr],
        dtype=tl.uint64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_kernel(flag_ptr, seq):
    # Device-side barrier, unbounded like a NCCL collective: both ranks issue
    # the same collectives in the same order, so a desync means the engine is
    # already broken. The flag lives in the peer GPU's memory. Read it with a
    # plain acquire load, as csrc/custom_collective_common.cuh does: PCIe P2P
    # between GeForce cards has no native atomics, so a remote
    # read-modify-write (the lab's atomic_add(flag, 0)) is not atomic and can
    # store a stale value over the peer's newer publish, leaving the flag
    # behind forever (the rare hang seen after many bursts).
    flag = _load_acquire_sys(flag_ptr)
    while flag < seq:
        flag = _load_acquire_sys(flag_ptr)


class AlexCTIpcAllGather:
    """Persistent P2P-mapped buffer pair plus flag protocol for TP2 payload
    exchange. `disabled` is True (on both ranks) when setup failed."""

    def __init__(
        self, cpu_group, device, rank: int, world: int, max_payload_bytes: int
    ):
        self.disabled = False
        self.reason = ""
        self.rank = rank
        self.world = world
        self.device = torch.device(device)
        self.max_payload = 0
        self.own_buf: torch.Tensor | None = None
        self.peer_buf: torch.Tensor | None = None
        self.own_flag: torch.Tensor | None = None
        self.peer_flag: torch.Tensor | None = None
        self._last_stream: torch.cuda.Stream | None = None
        self._consumed: torch.cuda.Event | None = None
        self.seq = 0

        if world != 2:
            self._disable(f"world size {world} != 2", log=False)
            return
        layout = None
        try:
            self.max_payload = int(max_payload_bytes)
            if self.device.type == "cuda" and self.max_payload > 0:
                slot = self.max_payload
                self.own_buf = torch.empty(
                    2 * slot + FLAG_BYTES, dtype=torch.uint8, device=self.device
                )
                self.own_flag = self.own_buf[-FLAG_BYTES:].view(torch.uint64)
                self.own_flag.zero_()
                torch.cuda.current_stream(self.device).synchronize()
                layout = slot
        except (TypeError, ValueError, RuntimeError):
            logger.exception("AlexCT IPC all-gather could not allocate its buffers")
        gathered: list = [None] * 2
        dist.all_gather_object(gathered, layout, group=cpu_group)
        if any(slot is None or slot != self.max_payload for slot in gathered):
            self._disable("buffer allocation failed or slot sizes differ")
            return

        local_handle = None
        try:
            _, local_handle = reduce_tensor(self.own_buf)
        except (TypeError, ValueError, RuntimeError):
            logger.exception("AlexCT IPC all-gather could not export its buffer")
        dist.all_gather_object(gathered, local_handle, group=cpu_group)
        if any(handle is None for handle in gathered):
            self._disable("CUDA-IPC handle export failed")
            return

        mapped = False
        try:
            peer_args = list(gathered[1 - rank])
            # CUDA IPC storage must be opened in the receiving device context:
            # reuse the local handle's encoded device for rebuild_cuda_tensor.
            peer_args[6] = local_handle[6]
            with torch.cuda.device(self.device):  # noqa: TID251 (lab-tested IPC path)
                self.peer_buf = rebuild_cuda_tensor(*peer_args)
                self.peer_flag = self.peer_buf[-FLAG_BYTES:].view(torch.uint64)
                self._consumed = torch.cuda.Event()
            mapped = True
        except (TypeError, ValueError, RuntimeError):
            logger.exception("AlexCT IPC all-gather could not map the peer buffer")
        if not self._both_ready(cpu_group, mapped):
            self._disable("peer buffer mapping failed")
            return
        if not self._both_ready(cpu_group, self._canary()):
            self._disable("P2P canary round trip failed")
            return

    @staticmethod
    def _both_ready(cpu_group, local: bool) -> bool:
        ready = torch.tensor(int(local), dtype=torch.int32, device="cpu")
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=cpu_group)
        return bool(ready.item())

    def _disable(self, reason: str, log: bool = True) -> None:
        if log:
            logger.warning(
                "AlexCT IPC all-gather disabled on rank %d: %s", self.rank, reason
            )
        self.disabled = True
        self.reason = reason
        self.own_buf = self.peer_buf = None
        self.own_flag = self.peer_flag = None

    def _canary(self) -> bool:
        """Symmetric round trip with a bounded host wait; this is the P2P
        check. Rank 0 expects the rank-1 marker and vice versa."""
        try:
            assert self.own_buf is not None and self.peer_buf is not None
            assert self.own_flag is not None and self.peer_flag is not None
            mine = 0xA0 | (self.rank & 1)
            expect = 0xA0 | ((1 - self.rank) & 1)
            self.seq = 1
            self.own_buf[0] = mine
            self.own_flag.fill_(1)
            torch.cuda.synchronize(self.device)  # noqa: TID251
            t0 = time.time()
            while self.peer_flag.item() < 1:
                if time.time() - t0 > CANARY_TIMEOUT_S:
                    return False
                time.sleep(0.005)
            torch.cuda.synchronize(self.device)  # noqa: TID251
            return self.peer_buf[0].item() == expect
        except Exception:
            logger.exception("AlexCT IPC all-gather canary raised")
            return False

    def order_stream(self) -> torch.cuda.Stream:
        """Current stream, made to wait for the previous exchange when that one
        ran on another stream (dual-batch overlap uses a comm stream)."""
        stream = torch.cuda.current_stream(self.device)
        if self._last_stream is not None and stream != self._last_stream:
            assert self._consumed is not None
            stream.wait_event(self._consumed)
        return stream

    def record_consumption(self, stream: torch.cuda.Stream) -> None:
        assert self._consumed is not None
        self._consumed.record(stream)
        self._last_stream = stream

    def begin(self, payload_bytes: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reserve the next round-robin slot. Returns (own_view, peer_view),
        each payload_bytes long. Call publish_and_wait() after the producer
        kernel and before the consumer kernel (all on the current stream)."""
        assert not self.disabled
        assert 0 < payload_bytes <= self.max_payload
        assert self.own_buf is not None and self.peer_buf is not None
        self.seq += 1
        off = ((self.seq - 1) & 1) * self.max_payload
        own = self.own_buf[off : off + payload_bytes]
        peer = self.peer_buf[off : off + payload_bytes]
        return own, peer

    def publish_and_wait(self) -> None:
        seq = self.seq
        _publish_kernel[(1,)](self.own_flag, seq)
        _wait_kernel[(1,)](self.peer_flag, seq)
