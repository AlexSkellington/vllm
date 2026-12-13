#!/usr/bin/env python3
"""Plan and stage the pinned Qwen4 BF16 to Ampere compressed-tensors conversion."""

import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import tempfile
from types import SimpleNamespace


MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
CONFIG_HASH = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
INDEX_HASH = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
IMATRIX_HASH = "bd4c409505b8062f87b5262a5d3ea50d31c972548384e7bfe9b758c640868910"
Q_RTN_HASH = "18e89110fe03ae28f1569ff20c5be305e3e67b09fce27c82841a9c35c3e085d7"
LAYERS, EXPERTS, INTERMEDIATE, HIDDEN, GROUP_SIZE = 40, 256, 512, 2048, 128
W5 = set(range(0, 5)) | set(range(10, 15)) | set(range(35, 40))
INDEX = "model.safetensors.index.json"
CONFIG = "config.json"
PLE_ROWS = 1_250_028
PLE_ROW_BYTES = 136
PLE = re.compile(
    r"model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight"
)
FUSED = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)")
SHARD = re.compile(r"model-\d{5}-of-00033\.safetensors")
CT_SUFFIXES = ("weight_packed", "weight_scale", "weight_shape")
IMATRIX_NAME = {
    "gate_proj": "ffn_gate_exps",
    "up_proj": "ffn_up_exps",
    "down_proj": "ffn_down_exps",
}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require_hash(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"SHA256 mismatch for {path}")


def load_json(path):
    return json.loads(path.read_bytes())


@dataclass(frozen=True)
class RoutedTensor:
    layer: int
    kind: str

    @property
    def bits(self):
        return 5 if self.layer in W5 else 4

    @property
    def projections(self):
        return ("down_proj",) if self.kind == "down_proj" else ("gate_proj", "up_proj")

    @property
    def shape(self):
        if self.kind == "down_proj":
            return EXPERTS, HIDDEN, INTERMEDIATE
        return EXPERTS, 2 * INTERMEDIATE, HIDDEN

    def split(self, tensor, projection):
        if projection == "gate_proj":
            return tensor[:INTERMEDIATE, :]
        if projection == "up_proj":
            return tensor[INTERMEDIATE:, :]
        return tensor

    def output_prefix(self, expert, projection):
        return f"model.language_model.layers.{self.layer}.mlp.experts.{expert}.{projection}"


def plan(config, index):
    text = config["text_config"]
    expected = (LAYERS, EXPERTS, INTERMEDIATE, HIDDEN, "bfloat16")
    actual = tuple(text[key] for key in (
        "num_hidden_layers", "num_experts", "moe_intermediate_size", "hidden_size", "dtype",
    ))
    if config.get("architectures") != ["Qwen4MoeForConditionalGeneration"] or actual != expected:
        raise ValueError("unsupported Qwen4 text configuration")
    if config.get("quantization_config") or text.get("quantization_config"):
        raise ValueError("source must be the original BF16 checkpoint")
    names = index["weight_map"]
    by_shard = defaultdict(list)
    routed, ple = {}, {}
    for name, shard in sorted(names.items()):
        if not SHARD.fullmatch(shard):
            raise ValueError(f"unexpected source shard {shard}")
        by_shard[shard].append(name)
        if match := FUSED.fullmatch(name):
            routed[name] = RoutedTensor(int(match[1]), match[2])
        elif match := PLE.fullmatch(name):
            ple[int(match[1])] = name
    expected_pairs = {(layer, kind) for layer in range(LAYERS)
                      for kind in ("gate_up_proj", "down_proj")}
    if {(r.layer, r.kind) for r in routed.values()} != expected_pairs:
        raise ValueError("expected precisely two fused main MoE matrices in every layer")
    if set(ple) != set(range(128)) or len(by_shard) != 33:
        raise ValueError("expected 128 PLE shards within 33 official checkpoint files")
    for suffix in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        parent = "model.language_model.layers.1.ple.ple_embedding."
        if parent + suffix not in names:
            raise ValueError(f"missing PLE buffer {suffix}")
    return by_shard, routed, ple


def quant_config():
    groups = {}
    for bits, indices in ((4, set(range(LAYERS)) - W5), (5, W5)):
        layers = "|".join(str(i) for i in sorted(indices))
        # Account for both the checkpoint and Qwen4 runtime path without a
        # broad Linear target. RoutedExperts queries its numbered projections.
        root = r"(?:model[.]language_model[.](?:model[.])?|language_model[.]model[.]|model[.])?"
        target = root + rf"layers[.](?:{layers})[.]mlp[.]experts[.]\d+[.](?:gate_proj|up_proj|down_proj)$"
        groups[f"routed_w{bits}"] = {
            "targets": ["re:^" + target],
            "weights": {
                "num_bits": bits, "type": "int", "symmetric": True, "strategy": "group",
                "group_size": GROUP_SIZE, "dynamic": False, "actorder": None,
                "observer": "memoryless_minmax",
            },
            "input_activations": None, "output_activations": None, "format": "pack-quantized",
        }
    return {
        "quant_method": "compressed-tensors", "format": "pack-quantized",
        "quantization_status": "compressed", "config_groups": groups, "ignore": [],
        "kv_cache_scheme": None, "global_compression_ratio": None,
    }


@dataclass(frozen=True)
class GGUFRecord:
    dims: tuple[int, ...]
    kind: int
    offset: int


class CalibratedStats:
    """Read the pinned official GGUF calibration, one expert row at a time."""

    def __init__(self, file):
        self.file = file
        self.records = {}
        self.offset = 0
        self.zero_rows = 0
        self.read_metadata()

    def read_exact(self, size):
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("truncated calibration file")
        return data

    def number(self, fmt):
        return struct.unpack("<" + fmt, self.read_exact(struct.calcsize("<" + fmt)))[0]

    def string(self):
        size = self.number("Q")
        if size > 65536:
            raise ValueError("invalid GGUF string length")
        return self.read_exact(size).decode("utf-8")

    def read_value(self, kind):
        if kind == 8:
            return self.string()
        if kind == 9:
            element_type, count = self.number("I"), self.number("Q")
            if element_type == 9 or count > 65536:
                raise ValueError("invalid GGUF array")
            return [self.read_value(element_type) for _ in range(count)]
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
               7: "?", 10: "Q", 11: "q", 12: "d"}
        if kind not in fmt:
            raise ValueError("invalid GGUF field type")
        return self.number(fmt[kind])

    def read_metadata(self):
        if self.read_exact(4) != b"GGUF" or self.number("I") != 3:
            raise ValueError("expected an official little-endian GGUF v3 importance matrix")
        tensors, fields = self.number("Q"), self.number("Q")
        if tensors != 2532 or fields != 5:
            raise ValueError("unexpected calibration record count")
        meta = {self.string(): self.read_value(self.number("I")) for _ in range(fields)}
        if (meta.get("general.type"), meta.get("imatrix.chunk_count"),
            meta.get("imatrix.chunk_size"), meta.get("imatrix.datasets")) != (
                "imatrix", 100, 512, ["parity/imatrix_corpus.txt"],
        ):
            raise ValueError("unexpected calibration identity or corpus")
        for _ in range(tensors):
            name = self.string()
            ndim = self.number("I")
            if not 1 <= ndim <= 4 or name in self.records:
                raise ValueError("invalid GGUF tensor descriptor")
            dims = tuple(self.number("Q") for _ in range(ndim))
            self.records[name] = GGUFRecord(dims, self.number("I"), self.number("Q"))
        self.offset = (self.file.tell() + 31) // 32 * 32
        self.file_size = self.file.seek(0, 2)
        self.counts = {}
        for layer in range(LAYERS):
            for projection in IMATRIX_NAME:
                self.verify_projection(layer, projection)
        if self.zero_rows != 183:
            raise ValueError("official calibration should have exactly 183 unseen expert projections")

    @staticmethod
    def base(layer, projection):
        return f"blk.{layer}.{IMATRIX_NAME[projection]}.weight"

    def descriptor(self, name, dims):
        r = self.records.get(name)
        if r is None or r.dims != dims or r.kind != 0:
            raise ValueError(f"missing or incompatible F32 calibration entry {name} {dims}")
        if self.offset + r.offset + math.prod(dims) * 4 > self.file_size:
            raise ValueError(f"truncated calibration entry {name}")
        return r

    def verify_projection(self, layer, projection):
        k = INTERMEDIATE if projection == "down_proj" else HIDDEN
        base = self.base(layer, projection)
        self.descriptor(base + ".in_sum2", (k, EXPERTS))
        record = self.descriptor(base + ".counts", (1, EXPERTS))
        self.file.seek(self.offset + record.offset)
        counts = struct.unpack(f"<{EXPERTS}f", self.read_exact(4 * EXPERTS))
        if any(not math.isfinite(n) or n < 0 for n in counts):
            raise ValueError(f"invalid expert counts in {base}")
        self.counts[base] = counts
        self.zero_rows += counts.count(0.0)

    def importance(self, layer, projection, expert, k):
        base = self.base(layer, projection)
        n = self.counts[base][expert]
        record = self.descriptor(base + ".in_sum2", (k, EXPERTS))
        self.file.seek(self.offset + record.offset + expert * k * 4)
        values = struct.unpack(f"<{k}f", self.read_exact(k * 4))
        if any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError(f"invalid importance in {base} expert {expert}")
        if n == 0:
            if any(values):
                raise ValueError(f"nonzero importance for unseen {base} expert {expert}")
            return None
        positive = [value for value in values if value > 0]
        if not positive:
            raise ValueError(f"zero importance for observed {base} expert {expert}")
        floor = math.fsum(positive) / len(positive) * 0.01
        return [(value if value > 0 else floor) / n for value in values]


@contextmanager
def calibration(path):
    require_hash(path, IMATRIX_HASH)
    with path.open("rb") as file:
        yield CalibratedStats(file)


def q_rtn_ops(path, torch, device):
    require_hash(path, Q_RTN_HASH)
    script = ast.parse(path.read_text())
    selected = [node for node in script.body if isinstance(node, ast.FunctionDef)
                and node.name in {"lsq_quant", "pack_to_int32"}]
    if len(selected) != 2:
        raise ValueError("missing verified q_rtn operations")
    lsq = next(node for node in selected if node.name == "lsq_quant")
    assignment = lsq.body[2]
    if not (isinstance(assignment, ast.Assign) and ast.unparse(assignment.targets[0]) == "dev"):
        raise ValueError("q_rtn device assignment changed")
    assignment.value = ast.copy_location(ast.parse("A.device", mode="eval").body, assignment.value)
    settings = SimpleNamespace(device=device, lsq_steps=9, lsq_gain="lsq")
    namespace = {"torch": torch, "math": math, "A": settings}
    tree = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["lsq_quant"], namespace["pack_to_int32"]


def verify_ple(path, ple, weights):
    sidecar = load_json(path)
    expected = ("ggml-q8_0-rows-v1", MODEL, REVISION, INDEX_HASH, CONFIG_HASH, 128, PLE_ROW_BYTES)
    fields = ("format", "source_model", "source_revision", "source_index_sha256",
              "source_config_sha256", "embedding_dim", "bytes_per_row")
    if tuple(sidecar[key] for key in fields) != expected or len(sidecar["shards"]) != 128:
        raise ValueError("Q8_0 PLE sidecar does not match the official BF16 snapshot")
    if (sidecar["rows"] != 128 * PLE_ROWS
            or sidecar["bytes"] != 128 * PLE_ROWS * PLE_ROW_BYTES):
        raise ValueError("Q8_0 PLE sidecar size mismatch")
    for i, row in enumerate(sidecar["shards"]):
        expected_path = f"shard_{i:03d}.q8_0"
        if (row["tensor"] != ple[i] or row["checkpoint_file"] != weights[ple[i]]
                or row["path"] != expected_path or row["row_start"] != i * PLE_ROWS
                or row["rows"] != PLE_ROWS):
            raise ValueError(f"Q8_0 PLE sidecar mapping mismatch at entry {i}")
        blob = path.parent / expected_path
        if blob.stat().st_size != PLE_ROWS * PLE_ROW_BYTES:
            raise ValueError(f"Q8_0 PLE data size mismatch at entry {i}")
        require_hash(blob, row["sha256"])
    return sha256(path)


def verify_shards(source, by_shard):
    if (source / "SOURCE_VERIFIED").read_text().strip() != REVISION:
        raise ValueError("BF16 download is incomplete")
    manifest = load_json(source / "source-manifest.json")
    if (manifest["repo"], manifest["revision"]) != (MODEL, REVISION):
        raise ValueError("incorrect source download manifest")
    entries = {item["rfilename"]: item for item in manifest["files"]}
    for name in sorted(by_shard):
        item = entries[name]
        blob = source / name
        if blob.stat().st_size != item["size"]:
            raise ValueError(f"BF16 shard size mismatch for {name}")
        require_hash(blob, item["lfs"]["sha256"])


def report(index, routed, ple):
    counts = {4: 0, 5: 0}
    packed_bytes = 0
    for spec in routed.values():
        experts, n, k = spec.shape
        counts[spec.bits] += experts * n * k
        packed_bytes += experts * n * (k * spec.bits // 8 + k // GROUP_SIZE * 2)
        packed_bytes += experts * len(spec.projections) * 16  # two int64 shape entries
    non_table_bf16 = int(index["metadata"]["total_size"]) - 2 * (
        sum(counts.values()) + len(ple) * PLE_ROWS * 128
    )
    return {
        "source_model": MODEL, "source_revision": REVISION,
        "q_rtn_sha256": Q_RTN_HASH, "imatrix_sha256": IMATRIX_HASH,
        "calibration_chunks": 100, "calibration_chunk_tokens": 512,
        "quantized_fused_tensors": len(routed), "separate_int4_and_int5_layers": {
            "4": sorted(set(range(LAYERS)) - W5), "5": sorted(W5),
        },
        "packed_expert_parameters": counts, "packed_expert_payload_bytes": packed_bytes,
        "preserved_non_table_payload_bytes": non_table_bf16,
        "excluded_bf16_ple_tensors": len(ple), "host_q8_0_payload_bytes": len(ple) * PLE_ROWS * PLE_ROW_BYTES,
        "required_moe_backend": "humming", "recommended_humming_input": {
            "dtype": "int8", "group_size": GROUP_SIZE, "allow_fallback": False,
        },
        "profile_scope": "source layout and proposed dispatch; requires two-GPU runtime validation",
    }


def write(source, dest, config, index, routed, ple, by_shard, stats, args, receipt):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if dest.exists():
        raise FileExistsError(dest)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("requested quantization device is unavailable")
    estimated = receipt["packed_expert_payload_bytes"] + receipt["preserved_non_table_payload_bytes"]
    if shutil.disk_usage(dest.parent).free < estimated + (4 << 30):
        raise OSError("destination lacks space for validated payload and staging reserve")
    quantize, pack = q_rtn_ops(args.q_rtn, torch, args.device)
    if args.native_lsq is not None:
        from qwen4_native_lsq import make_quantizer

        quantize = make_quantizer(args.native_lsq, args.quant_threads)
        receipt["native_lsq"] = {
            "library_sha256": sha256(args.native_lsq),
            "implementation": "AVX2 float32 scale search with BF16 group scales",
            "threads": args.quant_threads,
        }
    zero_rows = 0
    out_index = {}
    size = 0
    ple_names = set(ple.values())
    # One private staging directory with no partial checkpoint exposed as dest.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as temporary:
        stage = Path(temporary) / "checkpoint"
        stage.mkdir()
        if (source / "tokenizer-compat").is_dir():
            shutil.copytree(source / "tokenizer-compat", stage / "tokenizer-compat")
        for file in source.iterdir():
            if file.is_file() and (file.suffix in {".json", ".jinja", ".model", ".py", ".txt"} or
                                   file.name in {"LICENSE", "README.md", "README-tokenizer.md"}) and (
                file.name not in {CONFIG, INDEX, "source-manifest.json"}
            ):
                shutil.copy2(file, stage / file.name)
        for shard, expected_names in sorted(by_shard.items()):
            output = {}
            with safe_open(source / shard, framework="pt", device="cpu") as file:
                if set(expected_names) != set(file.keys()):
                    raise ValueError(f"safetensors index does not match {shard}")
                for name in expected_names:
                    if name in ple_names:
                        continue
                    tensor = file.get_tensor(name)
                    spec = routed.get(name)
                    if not spec:
                        output[name] = tensor
                        continue
                    if tuple(tensor.shape) != spec.shape or tensor.dtype != torch.bfloat16:
                        raise ValueError(f"unexpected official expert shape or type for {name}")
                    for expert, matrix in enumerate(tensor):
                        for projection in spec.projections:
                            matrix_part = spec.split(matrix, projection)
                            k = matrix_part.shape[1]
                            values = stats.importance(spec.layer, projection, expert, k)
                            zero_rows += values is None
                            importance = None if values is None else torch.tensor(values, dtype=torch.float32)
                            codes, scales = quantize(matrix_part, spec.bits, GROUP_SIZE, importance)
                            prefix = spec.output_prefix(expert, projection)
                            output[f"{prefix}.weight_packed"] = pack(codes, spec.bits)
                            output[f"{prefix}.weight_scale"] = scales.contiguous()
                            output[f"{prefix}.weight_shape"] = torch.tensor(matrix_part.shape, dtype=torch.int64)
            if output:
                save_file(output, stage / shard, metadata={"format": "pt"})
                if set(output) & out_index.keys():
                    raise ValueError("duplicate staging checkpoint tensor")
                out_index.update((name, shard) for name in output)
                size += sum(tensor.numel() * tensor.element_size() for tensor in output.values())
                print(f"{shard} complete", flush=True)
        if zero_rows != stats.zero_rows or out_index.keys() & ple_names:
            raise ValueError("importance or PLE routing coverage mismatch")
        if size != estimated:
            raise ValueError(f"calculated model payload {estimated} bytes, wrote {size} bytes")
        receipt.update({
            "q8_sidecar_manifest_sha256": verify_ple(args.ple, ple, index["weight_map"]),
            "unobserved_expert_projections": zero_rows, "weight_payload_bytes": size,
        })
        config["quantization_config"] = quant_config()
        with (stage / CONFIG).open("x") as file:
            json.dump(config, file, indent=2)
        with (stage / INDEX).open("x") as file:
            json.dump({"metadata": {"total_size": size}, "weight_map": out_index}, file, indent=2)
        (stage / "qwen4-routed-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--imatrix", type=Path)
    parser.add_argument("--q-rtn", type=Path)
    parser.add_argument("--ple", type=Path, help="verified ple-q8_0.json sidecar")
    parser.add_argument("--write", type=Path, help="write to a new staging checkpoint directory")
    parser.add_argument("--device", default="cpu", help="explicit q_rtn quantization device")
    parser.add_argument("--native-lsq", type=Path, help="validated CPU AVX2 scale search library")
    parser.add_argument("--quant-threads", type=int, default=3)
    args = parser.parse_args()
    if not re.fullmatch(r"cpu|cuda(?::\d+)?", args.device):
        parser.error("device must be cpu, cuda, or cuda:N")
    if args.native_lsq is not None and (args.device != "cpu" or args.quant_threads < 1):
        parser.error("native LSQ requires CPU device and positive thread count")
    require_hash(args.snapshot / INDEX, INDEX_HASH)
    require_hash(args.snapshot / CONFIG, CONFIG_HASH)
    config, index = load_json(args.snapshot / CONFIG), load_json(args.snapshot / INDEX)
    by_shard, routed, ple = plan(config, index)
    receipt = report(index, routed, ple)
    receipt["complete_bf16_shards"] = sum((args.snapshot / shard).is_file() for shard in by_shard)
    if args.write:
        if not all((args.imatrix, args.q_rtn, args.ple)):
            parser.error("--write requires --imatrix, --q-rtn and --ple")
        verify_shards(args.snapshot, by_shard)
        verify_ple(args.ple, ple, index["weight_map"])
        with calibration(args.imatrix) as stats:
            write(args.snapshot, args.write, config, index, routed, ple, by_shard, stats, args, receipt)
    elif args.imatrix:
        with calibration(args.imatrix) as stats:
            receipt["unobserved_expert_projections"] = stats.zero_rows
            receipt["verified_imatrix_projection_entries"] = len(stats.counts)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
