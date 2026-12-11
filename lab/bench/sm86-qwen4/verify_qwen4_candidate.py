"""Verify the staged Qwen4 checkpoint and its Q8_0 placement receipts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
RUNTIME = "077fd9224be9e3e23f4ee0deff1c21be5901675d"
PLE_BYTES = 21_760_487_424
EXPERT = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(weight_packed|weight_scale|weight_shape)$"
)


def decode(path):
    return json.loads(path.read_text())


def verify(root, sidecar, runtime):
    from safetensors import safe_open

    receipt = decode(root / "qwen4-routed-receipt.json")
    cfg = decode(root / "config.json")
    index = decode(root / "model.safetensors.index.json")
    runtime_receipt = decode(runtime)
    assert receipt["source_revision"] == REVISION
    assert cfg["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    assert runtime_receipt["source"] == RUNTIME
    with (sidecar / "ple-q8_0.json").open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == receipt["q8_sidecar_manifest_sha256"]
    assert sum(p.stat().st_size for p in sidecar.glob("*.q8_0")) == PLE_BYTES
    assert receipt["weight_payload_bytes"] == index["metadata"]["total_size"]
    assert (root / "tiktoken.model").is_file()
    assert (root / "tokenizer-compat/tokenizer.json").is_file()

    expected = index["weight_map"]
    bits_by_layer = {layer: int(bits) for bits, layers in receipt["separate_int4_and_int5_layers"].items()
                     for layer in layers}
    counts = Counter()
    total_keys = 0
    for filename in set(expected.values()):
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            actual = set(shard.keys())
            assert actual == {name for name, file in expected.items() if file == filename}
            total_keys += len(actual)
            for name in actual:
                if match := EXPERT.fullmatch(name):
                    layer, expert, projection, kind = match.groups()
                    out, cols = (2048, 512) if projection == "down_proj" else (512, 2048)
                    bits = bits_by_layer[int(layer)]
                    assert 0 <= int(expert) < 256
                    t = shard.get_slice(name)
                    if kind == "weight_packed":
                        assert t.get_dtype() == "I32" and t.get_shape() == [out, cols * bits // 32]
                    elif kind == "weight_scale":
                        assert t.get_dtype() == "BF16" and t.get_shape() == [out, cols // 128]
                    else:
                        assert t.get_dtype() == "I64" and t.get_shape() == [2]
                    counts[bits, kind] += 1
                elif ".ngram_embedding.shard_" in name:
                    raise ValueError("BF16 PLE table is still embedded in the LM checkpoint")
    for bits in (4, 5):
        for kind in ("weight_packed", "weight_scale", "weight_shape"):
            assert counts[bits, kind] == sum(n == bits for n in bits_by_layer.values()) * 256 * 3
    print(json.dumps({
        "source_revision": REVISION,
        "runtime_source": RUNTIME,
        "lm_weights_bytes": receipt["weight_payload_bytes"],
        "q8_sidecar_bytes": PLE_BYTES,
        "checkpoint_tensors": total_keys,
        "selected_w4_matrices": counts[4, "weight_packed"],
        "selected_w5_matrices": counts[5, "weight_packed"],
        "verified_shard_files": len(set(expected.values())),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("runtime_receipt", type=Path)
    args = parser.parse_args()
    verify(args.checkpoint, args.sidecar, args.runtime_receipt)
