"""runtime.py (Alex_C.T lab / Claude Duet, 2026-12-14): model-agnostic plumbing shared by the GPTQ drivers
(tools/as1/qwen4_builder/qwen4_gptq.py, tools/as1/alexct_gptq/alexct_gptq.py).

  SafeTensorsMap   lazy tensor / row reads from a sharded safetensors snapshot
  calib_tokens     calibration token ids from --calib-file (.txt / .npy / .json)
  DevicePlan       where the calibration runs: --device / --devices (same GPU model only), --stream / --max-gpu-gb
                   (low-VRAM: big per-layer tensors live in pinned CPU memory and move to the GPU when used)
  determinism()    the settings that make a GPU run repeat bit for bit on the same GPU model

Identity contract (checked by tools/as1/qwen4_builder/xdev_identity.py on the GPUs, and on CPU by the tests):
streaming and resident runs execute the *same* torch ops on the same device in the same order; only where a tensor
waits between ops changes (pinned CPU vs GPU), and copies are exact. Expert batches are fixed by the expert list and
--expert-batch, never by the number of devices, and each expert's Hessian is built from all of its tokens on the one
device that solves it, so splitting the batches over several same-model GPUs changes no bit either."""

import json
import os
import struct
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")      # cuda:N = nvidia-smi index N
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS

GIB = 2 ** 30


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def layer_ranges(text, n):
    if text in (None, "", "all"):
        return list(range(n))
    if text == "none":
        return []
    out = []
    for r in text.split(","):
        lo, _, hi = r.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return sorted(set(out))


def determinism():
    """No TF32, highest fp32 matmul precision, deterministic kernels (the 853564d6c block)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)


# ---------------------------------------------------------------------------------------------------- devices


class DevicePlan:
    """devices[0] runs the forward; expert (or dense target) batches go round-robin over all devices.

    stream: big per-layer tensors (hidden states, expert weights, dequantized experts) wait in pinned CPU memory
    ('home') and are copied to the device when an op needs them. Off: home = devices[0] (the old resident path).
    max_gpu_gb: caps each GPU's allocator (torch.cuda.set_per_process_memory_fraction) so a shared card is not
    overrun; with stream='auto' the driver switches to streaming when its estimate of the resident peak is above it."""

    def __init__(self, devices, stream=False, max_gpu_gb=None):
        if isinstance(devices, str):
            devices = devices.split(",")
        self.devices = [torch.device(d) for d in devices]
        kinds = {d.type for d in self.devices}
        if len(kinds) != 1:
            raise ValueError(f"mixed device types {sorted(kinds)}: use one kind per run")
        self.cuda = self.devices[0].type == "cuda"
        names = {self.name(d) for d in self.devices}
        if len(names) != 1:
            raise ValueError(f"mixed GPU models {sorted(names)}: results would differ by device; use one GPU model "
                             "per run (see xdev_identity.py)")
        if self.cuda and len({d.index for d in self.devices}) != len(self.devices):
            raise ValueError("a GPU is listed twice")
        self.primary = self.devices[0]
        self.max_gpu_gb = max_gpu_gb
        self.stream = bool(stream)
        self.home = torch.device("cpu") if self.stream else self.primary
        if self.cuda and max_gpu_gb:
            for d in self.devices:
                total = torch.cuda.get_device_properties(d).total_memory
                torch.cuda.set_per_process_memory_fraction(min(1.0, max_gpu_gb * GIB / total), d)

    @staticmethod
    def name(d):
        if d.type == "cuda":
            p = torch.cuda.get_device_properties(d)
            return f"{p.name} sm{p.major}{p.minor} {p.total_memory // 2**20} MiB"
        return d.type

    def describe(self):
        return {"devices": [str(d) for d in self.devices], "model": self.name(self.primary),
                "stream": self.stream, "max_gpu_gb": self.max_gpu_gb}

    def device_for(self, batch_index):
        return self.devices[batch_index % len(self.devices)]

    def to_home(self, t):
        """Park a tensor at home: pinned CPU memory when streaming from a GPU, else the primary device."""
        if t.device == self.home:
            return t
        t = t.to(self.home)
        return t.pin_memory() if (self.stream and self.cuda) else t

    @contextmanager
    def offloaded(self, module, keep=()):
        """Low-VRAM (streaming from a GPU): the module's parameters other than `keep` (names) wait at home while the
        block runs, e.g. a layer's attention and gate/up weights during its down_proj solve. Copies only, so the
        values and every result are unchanged; a no-op for resident runs and on CPU."""
        moved = []
        if self.stream and self.cuda and module is not None:
            for n, p in module.named_parameters():
                if n not in keep and p.device != self.home:
                    moved.append((p, p.device))
                    p.data = self.to_home(p.data)
        try:
            yield
        finally:
            for p, dev in moved:
                p.data = p.data.to(dev)

    def empty_home(self, *shape, dtype=torch.float32):
        t = torch.empty(*shape, dtype=dtype, device=self.home)
        return t.pin_memory() if (self.stream and self.cuda) else t

    def reset_peak(self):
        if self.cuda:
            for d in self.devices:
                torch.cuda.reset_peak_memory_stats(d)

    def peak_gib(self):
        if not self.cuda:
            return None
        return [round(torch.cuda.max_memory_allocated(d) / GIB, 2) for d in self.devices]

    def run_batches(self, n, fn):
        """fn(i, device) for batch i = 0..n-1, batch i on device_for(i). With several devices one thread per device
        (CUDA work overlaps; each batch's ops are the same as on one device). Results returned in batch order."""
        out = [None] * n
        if len(self.devices) == 1 or n <= 1:
            for i in range(n):
                out[i] = fn(i, self.device_for(i))
            return out
        from concurrent.futures import ThreadPoolExecutor

        def worker(k):
            dev = self.devices[k]
            if dev.type == "cuda":
                torch.cuda.set_device(dev)
            for i in range(k, n, len(self.devices)):
                out[i] = fn(i, dev)

        with ThreadPoolExecutor(len(self.devices)) as ex:
            for f in [ex.submit(worker, k) for k in range(len(self.devices))]:
                f.result()
        return out


def plan_from_args(args, estimate_gib=None):
    """--device / --devices, --stream / --max-gpu-gb -> DevicePlan. estimate_gib(stream) -> expected peak GiB per GPU
    (driver-specific); with --max-gpu-gb and no explicit --stream, streaming is chosen when the resident estimate is
    above the cap."""
    devices = getattr(args, "devices", None) or getattr(args, "device", "cpu")
    stream = getattr(args, "stream", None)
    cap = getattr(args, "max_gpu_gb", None)
    if stream is None or stream == "auto":
        stream = bool(cap) and estimate_gib is not None and estimate_gib(False) > cap
    plan = DevicePlan(devices, stream=stream, max_gpu_gb=cap)
    if plan.cuda:
        torch.cuda.set_device(plan.primary)
    return plan


def add_device_args(p):
    p.add_argument("--device", default="cpu", help="cpu or cuda[:N]: layer forward, H and GPTQ on that device")
    p.add_argument("--devices", help="cuda:0,cuda:1: split expert batches over same-model GPUs (forward on the first)")
    p.add_argument("--stream", dest="stream", action="store_const", const=True, default=None,
                   help="low-VRAM: hidden states and expert weights wait in pinned CPU memory, streamed per batch")
    p.add_argument("--no-stream", dest="stream", action="store_const", const=False)
    p.add_argument("--max-gpu-gb", type=float, help="cap per GPU; streams automatically if the estimate is above it")


# ---------------------------------------------------------------------------------------------------- weights


class SafeTensorsMap:
    """Lazy reads from a sharded safetensors snapshot: whole tensors via safetensors, rows via numpy memmap."""

    DT = {"BF16": (np.uint16, torch.bfloat16), "F16": (np.float16, None), "F32": (np.float32, None),
          "I64": (np.int64, None), "I32": (np.int32, None)}

    def __init__(self, root):
        self.root = Path(root)
        idx = self.root / "model.safetensors.index.json"
        if idx.is_file():
            self.where = json.loads(idx.read_text())["weight_map"]
        else:                                                    # single-file snapshot
            self.where = {}
            for f in sorted(self.root.glob("*.safetensors")):
                for k in self._read_header(f)[1]:
                    if k != "__metadata__":
                        self.where[k] = f.name
        self._hdr = {}
        self._mm = {}

    @staticmethod
    def _read_header(path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            return 8 + n, json.loads(f.read(n))

    def header(self, shard):
        if shard not in self._hdr:
            self._hdr[shard] = self._read_header(self.root / shard)
        return self._hdr[shard]

    def shape(self, name):
        return self.header(self.where[name])[1][name]["shape"]

    def get(self, name, dtype=torch.float32):
        from safetensors import safe_open
        with safe_open(self.root / self.where[name], framework="pt", device="cpu") as f:
            t = f.get_tensor(name)
            return t.to(dtype) if dtype is not None and t.is_floating_point() else t

    def rows(self, name, idx):
        """Rows idx (sorted int64 numpy) of a 2-D tensor, as float32 torch [len(idx), cols]."""
        shard = self.where[name]
        base, hdr = self.header(shard)
        meta = hdr[name]
        npdt, tdt = self.DT[meta["dtype"]]
        if shard not in self._mm:
            self._mm[shard] = np.memmap(self.root / shard, dtype=np.uint8, mode="r")
        lo, hi = meta["data_offsets"]
        arr = self._mm[shard][base + lo:base + hi].view(npdt).reshape(meta["shape"])
        out = np.ascontiguousarray(arr[idx])
        t = torch.from_numpy(out.view(np.int16) if tdt is torch.bfloat16 else out)
        return (t.view(torch.bfloat16) if tdt is torch.bfloat16 else t).float()


# ---------------------------------------------------------------------------------------------------- calibration


def calib_tokens(args, vocab_size):
    """[S, seq_len] int64 calibration tokens from --calib-file (.txt tokenized with the snapshot's tokenizer,
    .npy / .json token ids); sequences are taken evenly across the corpus."""
    n_seq = max(1, args.calib_tokens // args.seq_len)
    ids = []
    for p in map(Path, args.calib_file):
        if p.suffix == ".npy":
            ids.append(np.load(p).reshape(-1))
        elif p.suffix == ".json":
            ids.append(np.asarray(json.loads(p.read_text())).reshape(-1))
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.tokenizer or args.snapshot)
            ids.append(np.asarray(tok(p.read_text(encoding="utf-8"))["input_ids"]))
    ids = np.concatenate(ids).astype(np.int64)
    have = ids.size // args.seq_len
    if have == 0:
        raise ValueError(f"calibration corpus has {ids.size} tokens < one sequence of {args.seq_len}")
    if have < n_seq:
        log(f"note: corpus gives {have} sequences of {args.seq_len}, asked for {n_seq}; using {have}")
        n_seq = have
    pick = np.linspace(0, have - 1, n_seq).round().astype(np.int64)
    seqs = ids[:have * args.seq_len].reshape(have, args.seq_len)[pick]
    if (seqs >= vocab_size).any() or (seqs < 0).any():
        raise ValueError("token id outside the vocabulary")
    return torch.from_numpy(seqs)
