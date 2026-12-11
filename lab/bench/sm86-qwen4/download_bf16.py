"""Fetch and verify the original Qwen4 checkpoint at a pinned revision."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import quote
from urllib.request import urlopen


MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
ORIGIN = "https://huggingface.co"
WEIGHTS = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")


def get_manifest():
    with urlopen(f"{ORIGIN}/api/models/{MODEL}/revision/{REVISION}?blobs=true", timeout=30) as response:
        model = json.load(response)
    if model["sha"] != REVISION:
        raise ValueError("model revision mismatch")
    artifacts = [entry for entry in model["siblings"]
                 if WEIGHTS.fullmatch(entry["rfilename"])
                 or entry["rfilename"].endswith((".json", ".jinja", ".model", ".py", ".txt"))
                 or entry["rfilename"] in {"LICENSE", "README.md", "README-tokenizer.md"}]
    shards = [entry for entry in artifacts if WEIGHTS.fullmatch(entry["rfilename"])]
    if len(shards) != 33 or any(not entry.get("lfs", {}).get("sha256") for entry in shards):
        raise ValueError("incomplete official BF16 shard manifest")
    return artifacts


def verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    expected = entry.get("lfs", {}).get("sha256")
    with path.open("rb") as stream:
        if expected:
            return hashlib.file_digest(stream, "sha256").hexdigest() == expected
        digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest() == entry["blobId"]


def download(entry, directory, limit):
    name = entry["rfilename"]
    path = directory / name
    if verified(path, entry):
        print(f"verified existing {name}", flush=True)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_name(path.name + ".partial")
    if part.exists() and part.stat().st_size >= entry["size"] and not verified(part, entry):
        part.unlink()
    if not verified(part, entry):
        command = ["curl", "--fail", "--silent", "--show-error", "--location",
                   "--retry", "5", "--retry-delay", "2", "--connect-timeout", "12",
                   "--limit-rate", limit, "--continue-at", "-", "--output", str(part),
                   f"{ORIGIN}/{MODEL}/resolve/{REVISION}/{quote(name)}"]
        subprocess.run(command, check=True)
    if not verified(part, entry):
        raise ValueError(f"download checksum failed for {name}")
    part.replace(path)
    print(f"verified {name} ({entry['size']} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument("--limit-per-worker", default="20M")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    manifest = get_manifest()
    size = sum(x["size"] for x in manifest if not (args.directory / x["rfilename"]).exists())
    if shutil.disk_usage(args.directory).free < size + (10 << 30):
        raise OSError("insufficient staging space including the reserve")
    meta = {"repo": MODEL, "revision": REVISION, "files": manifest}
    (args.directory / "source-manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    small = [entry for entry in manifest if not WEIGHTS.fullmatch(entry["rfilename"])]
    for entry in small:
        download(entry, args.directory, args.limit_per_worker)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda entry: download(entry, args.directory, args.limit_per_worker),
                      (entry for entry in manifest if WEIGHTS.fullmatch(entry["rfilename"]))))
    (args.directory / "SOURCE_VERIFIED").write_text(REVISION + "\n")


if __name__ == "__main__":
    main()
