"""Build and verify a GGML Q8_0 host PLE sidecar from pinned Qwen4 BF16.

Usage:
    python qwen4_ple_q8.py build BF16_SNAPSHOT SIDECAR
    python qwen4_ple_q8.py verify BF16_SNAPSHOT SIDECAR

Only the PLE-containing safetensors files are required. The writer reads them
through read-only memory maps and bounds working allocations by --chunk-rows.
The sidecar is not a vLLM checkpoint. A serving backend must explicitly bind
it to PLE and verify RAM residency.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
INDEX_SHA256 = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
CONFIG_SHA256 = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
FORMAT = "ggml-q8_0-rows-v1"
MANIFEST = "ple-q8_0.json"
DIM = 128
ROWS_PER_TENSOR = 1_250_028
TENSOR_COUNT = 128
BLOCK = 32
GROUPS = DIM // BLOCK
Q8_BLOCK = np.dtype([("scale", "<f2"), ("codes", "i1", (BLOCK,))])
ROW_BYTES = GROUPS * Q8_BLOCK.itemsize
TENSOR_NAME = re.compile(
    r"model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\."
    r"shard_(\d+)\.weight"
)


@dataclass(frozen=True)
class TensorSource:
    index: int
    tensor: str
    file: Path
    offset: int
    rows: int

    def map_words(self):
        return np.memmap(
            self.file, mode="r", dtype="<u2", offset=self.offset,
            shape=(self.rows, DIM),
        )

    @property
    def sidecar_name(self):
        return f"shard_{self.index:03d}.q8_0"


def safetensors_header(path):
    file_size = path.stat().st_size
    with path.open("rb") as file:
        size_bytes = file.read(8)
        if len(size_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        size, = struct.unpack("<Q", size_bytes)
        if not 2 <= size <= min(100_000_000, file_size - 8):
            raise ValueError(f"Invalid safetensors header length in {path}")
        return json.loads(file.read(size)), 8 + size, file_size


def read_pinned_json(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path.name} does not match the pinned BF16 revision")
    return json.loads(data)


def checkpoint_sources(folder):
    model_index = read_pinned_json(
        folder / "model.safetensors.index.json", INDEX_SHA256,
    )
    config = read_pinned_json(folder / "config.json", CONFIG_SHA256)
    text = config["text_config"]
    if (
        config["model_type"] != "qwen4_moe"
        or text["dtype"] != "bfloat16"
        or text["split_ngram_parts"] != TENSOR_COUNT
        or text["ple_embed_dim"] != DIM * text["heads_per_ngram"] * (text["ngram_size"] - 1)
    ):
        raise ValueError("Unexpected pinned Qwen4 PLE architecture")
    entries = {}
    headers = {}
    for tensor, filename in model_index["weight_map"].items():
        match = TENSOR_NAME.fullmatch(tensor)
        if not match:
            continue
        index = int(match[1])
        if index in entries or filename != Path(filename).name:
            raise ValueError(f"Invalid PLE tensor or source path for {tensor}")
        path = folder / filename
        if path not in headers:
            headers[path] = safetensors_header(path)
        header, data_offset, file_size = headers[path]
        info = header.get(tensor)
        if not info or info["dtype"] != "BF16" or info["shape"] != [ROWS_PER_TENSOR, DIM]:
            raise ValueError(f"Unexpected BF16 shape or dtype for {tensor}")
        start, end = info["data_offsets"]
        if not (
            0 <= start < end <= file_size - data_offset
            and end - start == ROWS_PER_TENSOR * DIM * 2
            and start % 2 == 0
        ):
            raise ValueError(f"Invalid BF16 byte range for {tensor}")
        entries[index] = TensorSource(index, tensor, path, data_offset + start, ROWS_PER_TENSOR)
    if set(entries) != set(range(TENSOR_COUNT)):
        raise ValueError("The source must contain all 128 official PLE tensors")
    return [entries[i] for i in range(TENSOR_COUNT)]


def bf16_as_float(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def encode_rows(values):
    """Match quantize_row_q8_0_ref for FP32-expanded BF16 rows."""
    groups = np.asarray(values, dtype=np.float32).reshape(-1, GROUPS, BLOCK)
    if not np.isfinite(groups).all():
        raise ValueError("Nonfinite BF16 PLE value")
    magnitudes = np.abs(groups)
    scale = magnitudes.max(axis=2) / np.float32(127)
    inverse = np.zeros_like(scale)
    np.divide(np.float32(1), scale, out=inverse, where=scale != 0)
    scaled = groups * inverse[..., None]
    np.abs(scaled, out=magnitudes)
    rounded = np.floor(magnitudes)
    rounded += magnitudes - rounded >= np.float32(0.5)
    packed = np.empty(scale.shape, dtype=Q8_BLOCK)
    with np.errstate(over="raise"):
        packed["scale"] = scale
    if not np.isfinite(rounded).all() or (rounded > 127).any():
        raise ValueError("Invalid Q8_0 code")
    packed["codes"] = np.copysign(rounded, scaled)
    return packed


def decode_rows(blocks):
    values = blocks["codes"].astype(np.float32)
    values *= blocks["scale"].astype(np.float32)[..., None]
    return values.reshape(-1, DIM)


def encode_reference(row):
    """Slow scalar oracle with C float32 operations and roundf ties."""
    chunks = []
    for start in range(0, DIM, BLOCK):
        group = row[start:start + BLOCK]
        scale = np.float32(max(abs(float(x)) for x in group)) / np.float32(127)
        inverse = np.float32(1) / scale if scale else np.float32(0)
        codes = []
        for x in group:
            scaled = float(np.float32(x * inverse))
            codes.append(int(math.copysign(math.floor(abs(scaled) + 0.5), scaled)))
        chunks.append(struct.pack("<e32b", float(scale), *codes))
    return b"".join(chunks)


def write_tensor(source, path, chunk_rows):
    mapped = source.map_words()
    digest = hashlib.sha256()
    with path.open("xb") as output:
        for start in range(0, source.rows, chunk_rows):
            block = encode_rows(bf16_as_float(mapped[start:start + chunk_rows]))
            data = memoryview(block).cast("B")
            output.write(data)
            digest.update(data)
    return digest.hexdigest()


def build(folder, output, chunk_rows):
    sources = checkpoint_sources(folder)
    size = sum(source.rows for source in sources) * ROW_BYTES
    if output.exists():
        raise FileExistsError(output)
    if shutil.disk_usage(output.parent).free < size:
        raise OSError(f"{output.parent} requires at least {size:,} free bytes")
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temp:
        stage = Path(temp) / "sidecar"
        stage.mkdir()
        shards = []
        offset = 0
        for source in sources:
            name = source.sidecar_name
            digest = write_tensor(source, stage / name, chunk_rows)
            shards.append({
                "tensor": source.tensor, "checkpoint_file": source.file.name,
                "path": name, "row_start": offset, "rows": source.rows, "sha256": digest,
            })
            offset += source.rows
            print(f"Q8_0 PLE {source.index + 1}/{TENSOR_COUNT}  {offset:,} rows", flush=True)
        manifest = {
            "format": FORMAT, "source_model": MODEL, "source_revision": REVISION,
            "source_index_sha256": INDEX_SHA256, "source_config_sha256": CONFIG_SHA256,
            "rows": offset, "embedding_dim": DIM, "bytes_per_row": ROW_BYTES,
            "bytes": size, "shards": shards,
        }
        (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, output)
    return manifest


class HostQ8Table:
    """Reference row gather over the binary sidecar, via CPU memory maps."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / MANIFEST).read_text(encoding="utf-8"))
        m = self.manifest
        if (
            m["format"] != FORMAT or m["source_model"] != MODEL
            or m["source_revision"] != REVISION or m["source_index_sha256"] != INDEX_SHA256
            or m["source_config_sha256"] != CONFIG_SHA256
            or m["embedding_dim"] != DIM or m["bytes_per_row"] != ROW_BYTES
        ):
            raise ValueError("Unexpected Qwen4 sidecar metadata")
        self._maps = {}
        ends = []
        offset = 0
        for index, shard in enumerate(m["shards"]):
            if (
                shard["path"] != f"shard_{index:03d}.q8_0"
                or shard["row_start"] != offset
                or not isinstance(shard["rows"], int)
                or shard["rows"] <= 0
            ):
                raise ValueError(f"Invalid shard layout at {index}")
            offset += shard["rows"]
            ends.append(offset)
        if not offset or offset != m["rows"] or m["bytes"] != offset * ROW_BYTES:
            raise ValueError("Inconsistent Q8_0 row count or payload size")
        self._ends = np.asarray(ends, dtype=np.int64)

    def shard(self, index):
        if index not in self._maps:
            item = self.manifest["shards"][index]
            weight_file = self.folder / item["path"]
            if weight_file.stat().st_size != item["rows"] * ROW_BYTES:
                raise ValueError(f"Truncated or oversized Q8_0 shard {weight_file}")
            self._maps[index] = np.memmap(
                weight_file, dtype=Q8_BLOCK, mode="r", shape=(item["rows"], GROUPS),
            )
        return self._maps[index]

    def gather(self, row_ids):
        ids = np.asarray(row_ids)
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("PLE row IDs must be integers")
        flat = ids.ravel()
        if (flat < 0).any() or (flat >= self._ends[-1]).any():
            raise IndexError("PLE row ID is outside the checkpoint table")
        indices = self._ends.searchsorted(flat, side="right")
        values = np.empty((flat.size, DIM), dtype=np.float32)
        for index in np.unique(indices):
            positions = np.flatnonzero(indices == index)
            offset = self.manifest["shards"][index]["row_start"]
            values[positions] = decode_rows(self.shard(index)[flat[positions] - offset])
        return values.reshape(*ids.shape, DIM)


def verify(folder, sidecar, rows_per_tensor):
    sources = checkpoint_sources(folder)
    table = HostQ8Table(sidecar)
    shards = table.manifest["shards"]
    if len(shards) != len(sources):
        raise ValueError("Wrong number of Q8_0 shards")
    rng = np.random.default_rng(86)
    counts = Counter()
    max_error = 0.0
    sum_squared = 0.0
    for source, item in zip(sources, shards):
        if (
            item["tensor"] != source.tensor or item["rows"] != source.rows
            or item["checkpoint_file"] != source.file.name
        ):
            raise ValueError(f"Wrong sidecar source for {source.tensor}")
        packed = table.shard(source.index)
        with (table.folder / item["path"]).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Q8_0 sidecar hash mismatch for {source.tensor}")
        indices = np.unique(np.r_[
            0, source.rows - 1, rng.integers(0, source.rows, size=rows_per_tensor - 2),
        ])
        original = bf16_as_float(source.map_words()[indices])
        for local_id, row, raw in zip(indices, original, packed[indices]):
            if encode_reference(row) != raw.tobytes():
                raise ValueError(f"Q8_0 reference mismatch in {source.tensor} row {local_id}")
        recovered = table.gather(indices + item["row_start"])
        errors = recovered.astype(np.float64) - original
        counts["checked_rows"] += indices.size
        counts["checked_values"] += original.size
        max_error = max(max_error, float(np.max(np.abs(errors))))
        sum_squared += float(np.sum(errors * errors))
        del table._maps[source.index]
    return dict(counts) | {
        "payload_bytes": table.manifest["bytes"], "max_absolute_error": max_error,
        "rmse": math.sqrt(sum_squared / counts["checked_values"]),
        "source_revision": REVISION,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build")
    verify_parser = subparsers.add_parser("verify")
    for command in (build_parser, verify_parser):
        command.add_argument("bf16_snapshot", type=Path)
        command.add_argument("sidecar", type=Path)
    build_parser.add_argument("--chunk-rows", type=int, default=32768)
    verify_parser.add_argument("--rows-per-tensor", type=int, default=8)
    args = parser.parse_args()
    if args.command == "build":
        if not 1 <= args.chunk_rows <= 131072:
            parser.error("--chunk-rows must be between 1 and 131072")
        manifest = build(args.bf16_snapshot, args.sidecar, args.chunk_rows)
        print(json.dumps({k: v for k, v in manifest.items() if k != "shards"}))
    else:
        if not 2 <= args.rows_per_tensor <= 4096:
            parser.error("--rows-per-tensor must be between 2 and 4096")
        print(json.dumps(verify(args.bf16_snapshot, args.sidecar, args.rows_per_tensor)))


if __name__ == "__main__":
    main()
