# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# AlexCT INT8 all-reduce: CPU tests for the gating, transport choice and
# fallback; GPU tests (skipped without CUDA) for the kernels.
# Credit: Alex_C.T
"""CPU: settings parsing, size-first applies(), create() transport choice,
the communicator falling through to its normal backends, and the torch
reference numerics. GPU (skipped on CPU): Triton kernels vs the reference and
the TP2 IPC dequant kernel vs the NCCL one, bit for bit."""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.device_communicators import alexct_int8_allreduce as i8

Config = i8.AlexCTInt8Config


def on(**extra: str) -> Config:
    env = {"ALEXCT_AR_INT8": "1"}
    env.update(extra)
    cfg = Config.from_env(env)
    assert cfg.enabled and not cfg.error, cfg
    return cfg


# --------------------------------------------------------------------------
# settings


def test_default_is_off():
    cfg = Config.from_env({})
    assert not cfg.enabled and cfg.error == ""
    # The lab build defaulted to on; the landed path does not.
    assert not Config.from_env({"LAB_AR_INT8_MODE": "0"}).enabled


def test_lab_names_are_fallbacks():
    cfg = Config.from_env({"LAB_AR_INT8": "1", "LAB_AR_INT8_MODE": "0"})
    assert cfg.enabled and cfg.mode == 0
    cfg = Config.from_env(
        {"LAB_AR_INT8": "1", "LAB_AR_INT8_GROUP": "32", "ALEXCT_AR_INT8_GROUP": "8"}
    )
    assert cfg.group == 8
    assert not Config.from_env({"ALEXCT_AR_INT8": "0", "LAB_AR_INT8": "1"}).enabled


def test_values_parsed():
    cfg = on(
        ALEXCT_AR_INT8_MIN="4096",
        ALEXCT_AR_INT8_MODE="2",
        ALEXCT_AR_INT8_GROUP="8",
        ALEXCT_AR_INT8_SCALE="FP32",
        ALEXCT_AR_INT8_SLICE="65536",
        ALEXCT_AR_INT8_NCCL="1",
        ALEXCT_AR_IPC="0",
        ALEXCT_AR_IPC_MAX_MB="4",
    )
    assert (cfg.min_numel, cfg.mode, cfg.group) == (4096, 2, 8)
    assert cfg.scale_dtype is torch.float32 and cfg.scale_bytes == 4
    assert cfg.slice_numel == 65536 and cfg.allow_nccl and not cfg.ipc
    assert cfg.ipc_max_mb == 4
    assert cfg.bytes_per_elem == pytest.approx(1.5)
    assert "group=8" in cfg.describe()


@pytest.mark.parametrize(
    "key,value",
    [
        ("ALEXCT_AR_INT8_GROUP", "12"),
        ("ALEXCT_AR_INT8_GROUP", "1024"),
        ("ALEXCT_AR_INT8_GROUP", "1"),
        ("ALEXCT_AR_INT8_MODE", "3"),
        ("ALEXCT_AR_INT8_SCALE", "bf16"),
        ("ALEXCT_AR_INT8_MIN", "lots"),
        ("ALEXCT_AR_INT8_MIN", "8"),
        ("ALEXCT_AR_INT8_SLICE", "4"),
    ],
)
def test_bad_values_turn_the_path_off(key, value):
    cfg = Config.from_env({"ALEXCT_AR_INT8": "1", key: value})
    assert not cfg.enabled and cfg.error
    ar, status = i8.AlexCTInt8AllReduce.create(
        cfg, cpu_group=None, device=None, rank=0, world=2
    )
    assert ar is None and cfg.error in status


def test_module_settings_are_read_once(monkeypatch):
    before = i8.enabled()
    assert before == i8.CONFIG.enabled
    monkeypatch.setenv("ALEXCT_AR_INT8", "0" if before else "1")
    assert i8.enabled() == before


# --------------------------------------------------------------------------
# applies(): size first, then shape / dtype / device / capture


class Probe:
    """Tensor stand-in that records which properties applies() reads."""

    def __init__(self, n, dtype=torch.bfloat16, cuda=True, contiguous=True):
        self.n, self._dtype, self._cuda, self._contig = n, dtype, cuda, contiguous
        self.seen: list[str] = []

    def numel(self):
        self.seen.append("numel")
        return self.n

    @property
    def dtype(self):
        self.seen.append("dtype")
        return self._dtype

    @property
    def is_cuda(self):
        self.seen.append("is_cuda")
        return self._cuda

    def is_contiguous(self):
        self.seen.append("is_contiguous")
        return self._contig


class FakeIpc:
    def __init__(self, max_payload=32 << 20, disabled=False, reason=""):
        self.max_payload = max_payload
        self.disabled = disabled
        self.reason = reason
        self.rank = 0
        self.calls: list = []

    def __getattr__(self, name):  # any transport use in a fallback test fails
        raise AssertionError(f"transport touched: {name}")


def ipc_instance(cfg: Config, **kw) -> i8.AlexCTInt8AllReduce:
    return i8.AlexCTInt8AllReduce(cfg, rank=0, world=2, ipc=FakeIpc(**kw))


@pytest.fixture
def not_capturing(monkeypatch):
    calls = []

    def capturing():
        calls.append(1)
        return False

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)
    return calls


def test_small_messages_stop_at_numel(not_capturing):
    ar = ipc_instance(on())
    p = Probe(ar.min_numel - 16)
    assert not ar.applies(p)
    assert p.seen == ["numel"]
    assert not not_capturing
    assert ar.maybe_all_reduce(p) is None


def test_large_bf16_cuda_message_applies(not_capturing):
    ar = ipc_instance(on())
    assert ar.applies(Probe(ar.min_numel))
    assert ar.applies(Probe(ar.min_numel * 3, dtype=torch.float16))
    assert len(not_capturing) == 2


@pytest.mark.parametrize(
    "probe_kw",
    [
        dict(dtype=torch.float32),
        dict(dtype=torch.int8),  # the ngram embedding all-reduces int8 views
        dict(cuda=False),
        dict(contiguous=False),
    ],
)
def test_large_message_rejected(not_capturing, probe_kw):
    ar = ipc_instance(on())
    assert not ar.applies(Probe(ar.min_numel, **probe_kw))
    assert ar.maybe_all_reduce(Probe(ar.min_numel, **probe_kw)) is None


def test_ragged_size_rejected(not_capturing):
    ar = ipc_instance(on())
    assert not ar.applies(Probe(ar.min_numel + 3))


def test_capture_rejected(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    ar = ipc_instance(on())
    assert not ar.applies(Probe(ar.min_numel))


def test_custom_min(not_capturing):
    ar = ipc_instance(on(ALEXCT_AR_INT8_MIN="4096"))
    assert ar.min_numel == 4096
    assert ar.applies(Probe(4096)) and not ar.applies(Probe(4080))


# --------------------------------------------------------------------------
# create(): transport choice; every branch is decided the same on all ranks


class Factory:
    def __init__(self, **kw):
        self.kw = kw
        self.calls: list = []

    def __call__(self, cpu_group, device, rank, world, max_payload_bytes):
        self.calls.append((rank, world, max_payload_bytes))
        return FakeIpc(**self.kw)


NCCL = SimpleNamespace(disabled=False)
NCCL_OFF = SimpleNamespace(disabled=True)


def create(cfg, world=2, factory=None, pynccl=NCCL):
    return i8.AlexCTInt8AllReduce.create(
        cfg,
        cpu_group=None,
        device=None,
        rank=0,
        world=world,
        pynccl_comm=pynccl,
        ipc_factory=factory,
    )


def test_create_off_by_default():
    f = Factory()
    ar, status = create(Config.from_env({}), factory=f)
    assert ar is None and "not set" in status and not f.calls


def test_create_world_one():
    ar, status = create(on(), world=1, factory=Factory())
    assert ar is None and "world size 1" in status


def test_create_tp2_ipc():
    f = Factory(max_payload=1 << 20)
    ar, status = create(on(ALEXCT_AR_IPC_MAX_MB="1"), factory=f)
    assert status == "on" and ar is not None and ar.transport == "ipc"
    assert f.calls == [(0, 2, 1 << 20)]
    # Slices fit one IPC slot: 1 MiB / (16 + 2 bytes) groups, whole groups.
    assert ar._slice == ((1 << 20) // 18) * 16
    assert "transport=ipc" in ar.describe()


def test_create_tp2_slice_capped_by_setting():
    ar, _ = create(on(), factory=Factory())
    assert ar is not None and ar._slice == 2 << 20


def test_create_ipc_too_small_for_a_group():
    ar, status = create(on(), factory=Factory(max_payload=10))
    assert ar is None and "too small" in status


def test_create_ipc_failure_stays_off_without_nccl():
    f = Factory(disabled=True, reason="P2P canary round trip failed")
    ar, status = create(on(), factory=f)
    assert ar is None
    assert "canary" in status and "ALEXCT_AR_INT8_NCCL=1" in status


def test_create_ipc_failure_uses_nccl_when_allowed():
    f = Factory(disabled=True, reason="peer buffer mapping failed")
    ar, status = create(on(ALEXCT_AR_INT8_NCCL="1"), factory=f)
    assert status == "on" and ar is not None and ar.transport == "nccl"
    assert ar._slice == 2 << 20


def test_create_ipc_off_skips_setup():
    f = Factory()
    ar, status = create(on(ALEXCT_AR_IPC="0"), factory=f)
    assert ar is None and "ALEXCT_AR_IPC=0" in status and not f.calls
    ar, status = create(on(ALEXCT_AR_IPC="0", ALEXCT_AR_INT8_NCCL="1"), factory=f)
    assert ar is not None and ar.transport == "nccl" and not f.calls


def test_create_tp4_needs_nccl_opt_in():
    f = Factory()
    ar, status = create(on(), world=4, factory=f)
    assert ar is None and "TP4" in status and not f.calls
    ar, _ = create(on(ALEXCT_AR_INT8_NCCL="1"), world=4, factory=f)
    assert ar is not None and ar.transport == "nccl" and not f.calls


def test_create_nccl_unavailable():
    ar, status = create(
        on(ALEXCT_AR_INT8_NCCL="1"), world=4, factory=Factory(), pynccl=NCCL_OFF
    )
    assert ar is None and "pynccl unavailable" in status


# --------------------------------------------------------------------------
# the communicator: INT8 first, normal backends when it declines


def _bare_communicator(ar, monkeypatch, reduced):
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

    comm = CudaCommunicator.__new__(CudaCommunicator)
    comm.alexct_ar_int8 = ar
    comm.fi_ar_comm = None
    comm.pynccl_comm = None
    comm.qr_comm = None
    comm.fi_pcie_ipc_ar_comm = None
    comm.use_aiter_allreduce = False
    comm.aiter_ar_comm = None
    comm.ca_comm = None
    comm.symm_mem_comm = None
    comm.device_group = None

    def fake_all_reduce(t, group=None):
        reduced.append(t.numel())
        t.mul_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    return comm


class Declines:
    min_numel = 8

    def __init__(self):
        self.seen: list[int] = []

    def maybe_all_reduce(self, x):
        self.seen.append(x.numel())
        return None


class Takes(Declines):
    def maybe_all_reduce(self, x):
        self.seen.append(x.numel())
        return x + 100


def test_communicator_without_int8(monkeypatch):
    reduced: list[int] = []
    comm = _bare_communicator(None, monkeypatch, reduced)
    out = comm.all_reduce(torch.ones(4))
    assert torch.equal(out, torch.full((4,), 2.0)) and reduced == [4]


def test_communicator_small_message_skips_int8(monkeypatch):
    reduced: list[int] = []
    ar = Declines()
    comm = _bare_communicator(ar, monkeypatch, reduced)
    comm.all_reduce(torch.ones(4))
    assert ar.seen == [] and reduced == [4]


def test_communicator_falls_back_when_int8_declines(monkeypatch):
    reduced: list[int] = []
    ar = Declines()
    comm = _bare_communicator(ar, monkeypatch, reduced)
    out = comm.all_reduce(torch.ones(16))
    assert ar.seen == [16] and reduced == [16]
    assert torch.equal(out, torch.full((16,), 2.0))


def test_communicator_uses_int8_result(monkeypatch):
    reduced: list[int] = []
    ar = Takes()
    comm = _bare_communicator(ar, monkeypatch, reduced)
    out = comm.all_reduce(torch.ones(16))
    assert ar.seen == [16] and reduced == []
    assert torch.equal(out, torch.full((16,), 101.0))


def test_communicator_real_object_falls_back_on_cpu(monkeypatch):
    # A real AlexCTInt8AllReduce declines CPU tensors, so the normal path runs.
    reduced: list[int] = []
    ar = ipc_instance(on(ALEXCT_AR_INT8_MIN="16"))
    comm = _bare_communicator(ar, monkeypatch, reduced)
    out = comm.all_reduce(torch.ones(32, dtype=torch.bfloat16))
    assert reduced == [32] and out.dtype == torch.bfloat16


# --------------------------------------------------------------------------
# reference numerics (the torch twin of the Triton kernels)


def _parts(n=4096, world=2, seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    xs = [torch.randn(n, generator=g).to(dtype) for _ in range(world)]
    # A few outlier channels, like real residual-stream partial sums.
    for x in xs:
        x[::509] *= 40
    return xs


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("group", [8, 16, 32])
def test_reference_error_bound(mode, group):
    cfg = on(ALEXCT_AR_INT8_MODE=str(mode), ALEXCT_AR_INT8_GROUP=str(group))
    xs = _parts()
    out = i8.reference_all_reduce(xs, cfg).float()
    exact = sum(x.float() for x in xs)
    # Per rank, per element: half a code step in the companded domain,
    # mapped back through the expansion (derivative bound), plus bf16 output.
    bound = torch.zeros_like(exact)
    for x in xs:
        xf = x.float().reshape(-1, group)
        if mode == 0:
            step = xf.abs().amax(1, keepdim=True) / 254
            b = step.expand_as(xf)
        elif mode == 1:
            m = xf.abs().amax(1, keepdim=True).sqrt()
            y = xf.abs().sqrt()
            b = 2 * (y + m / 254) * (m / 254)
        else:
            m = xf.abs().amax(1, keepdim=True).pow(1 / 3)
            y = xf.abs().pow(1 / 3)
            b = 3 * (y + m / 254) ** 2 * (m / 254)
        bound += b.reshape(-1) * 1.01  # fp16 scale rounding, bf16 output of it
    bound += exact.abs() * 2**-8 + 1e-6  # bf16 output rounding
    assert torch.all((out - exact).abs() <= bound)


def test_reference_zero_and_max_elements():
    cfg = on()
    x = torch.zeros(64, dtype=torch.bfloat16)
    x[5] = 3.0
    x[40] = -7.0
    out = i8.reference_all_reduce([x, torch.zeros_like(x)], cfg)
    assert out[0] == 0 and out[17] == 0  # zeros stay zero, in any group
    # The group maximum is carried by the scale: exact up to fp16 rounding.
    assert out[5].item() == pytest.approx(3.0, rel=2e-3)
    assert out[40].item() == pytest.approx(-7.0, rel=2e-3)


def test_reference_rank_order_is_fixed():
    cfg = on()
    xs = _parts(seed=3)
    a = i8.reference_all_reduce(xs, cfg)
    b = i8.reference_all_reduce(xs, cfg)
    assert torch.equal(a, b)


# --------------------------------------------------------------------------
# GPU: Triton kernels (skipped without CUDA)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("group,scale", [(16, "fp16"), (8, "fp16"), (16, "fp32")])
def test_kernels_match_reference(mode, group, scale):
    from vllm.triton_utils import triton

    cfg = on(
        ALEXCT_AR_INT8_MODE=str(mode),
        ALEXCT_AR_INT8_GROUP=str(group),
        ALEXCT_AR_INT8_SCALE=scale,
    )
    n = 1 << 16
    xs = [x.cuda() for x in _parts(n=n, seed=mode)]
    ng = n // group
    R = max(1, 512 // group)
    grid = (triton.cdiv(ng, R),)
    qs, ss = [], []
    for x in xs:
        q = torch.empty(n, dtype=torch.int8, device="cuda")
        s = torch.empty(ng, dtype=cfg.scale_dtype, device="cuda")
        i8._quant_kernel[grid](x, q, s, ng, MODE=mode, R=R, G=group)
        rq, rs = i8.reference_quantize(x.cpu(), mode, group, cfg.scale_dtype)
        # tl.sqrt / exp / log can differ from torch in the last bit, which
        # moves a code by one at a rounding tie.
        assert (q.cpu().reshape(-1, group).int() - rq.int()).abs().max() <= 1
        assert torch.allclose(s.cpu().float(), rs.float(), rtol=1e-3)
        qs.append(q)
        ss.append(s)
    out2 = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    i8._dequant_sum2_kernel[grid](
        qs[0], ss[0], qs[1], ss[1], out2, ng, MODE=mode, R=R, G=group
    )
    out_n = torch.empty_like(out2)
    q2, s2 = torch.stack(qs), torch.stack(ss)
    i8._dequant_sum_kernel[grid](
        q2, s2, out_n, ng, n, ng, WORLD=2, MODE=mode, R=R, G=group
    )
    # Both transports' consumers must agree bit for bit.
    assert torch.equal(out2, out_n)
    ref = i8.reference_dequant_sum(
        [(q.cpu().reshape(-1, group), s.cpu()) for q, s in zip(qs, ss)],
        mode,
        torch.bfloat16,
    )
    assert torch.allclose(out2.cpu().float(), ref.float(), rtol=2**-7, atol=1e-6)
