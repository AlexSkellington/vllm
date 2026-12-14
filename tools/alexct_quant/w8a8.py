#!/usr/bin/env python3
"""w8a8.py (Claude Duet for Alex_C.T, 2026-12-14): SmoothQuant W8A8 calibration files for the fork's opt-in
VLLM_ALEXCT_W8A8 path (vllm/model_executor/layers/quantization/alexct_w8a8.py). Model-agnostic: layers are keyed by
their vLLM prefix, so any model whose BF16 linears the runtime converts can be calibrated the same way.

The runtime quantizes BF16 weights to int8 at load (per output row, after smoothing), so there is no checkpoint to
rebuild; this tool only makes the calibration file (per-input-channel max |x| of every candidate layer, recorded by
the real served model in eager mode).

  calibrate  run vLLM with VLLM_ALEXCT_W8A8_CALIB=1 on a text corpus (and optional images for the vision tower),
             collect the per-channel input max from every TP rank, write one file
  merge      elementwise max of several files (text run + image run, two corpora, ...)
  info       per-layer outlier ratio (max / median channel), the layers per-token int8 finds hardest first

usage:
  python3 tools/alexct_quant/w8a8.py calibrate --model SNAP --out calib.safetensors --calib-file corpus.txt \\
      [--calib-file more.txt] [--num-seqs 128] [--seq-len 2048] [--tp 2] [--images DIR --num-images 64] \\
      [--max-model-len 4096] [--gpu-mem 0.88] [--llm-arg key=json ...]
  python3 tools/alexct_quant/w8a8.py merge OUT IN [IN ...]
  python3 tools/alexct_quant/w8a8.py info FILE [--top 20] [--group qsa_qkv]
"""

import argparse
import base64
import datetime
import importlib.util
import json
import mimetypes
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MATH_PATH = REPO / "vllm/model_executor/layers/quantization/utils/alexct_w8a8_math.py"


def load_math():
    """The runtime's own math module, loaded by path (no vLLM import needed for merge / info)."""
    spec = importlib.util.spec_from_file_location("alexct_w8a8_math", MATH_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["alexct_w8a8_math"] = mod
    spec.loader.exec_module(mod)
    return mod


def read_corpus(paths, tokenizer):
    ids = []
    for p in paths:
        p = Path(p)
        if p.suffix == ".npy":
            import numpy as np

            ids.extend(int(t) for t in np.load(p).reshape(-1))
        elif p.suffix == ".json":
            data = json.loads(p.read_text())
            ids.extend(int(t) for t in (data if isinstance(data, list) else data["ids"]))
        else:
            ids.extend(tokenizer.encode(p.read_text(errors="replace"), add_special_tokens=False))
    return ids


def image_messages(directory, limit, prompt):
    files = sorted(f for f in Path(directory).iterdir() if (mimetypes.guess_type(f.name)[0] or "").startswith("image/"))
    for f in files[:limit]:
        mime = mimetypes.guess_type(f.name)[0]
        url = f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode()
        yield [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": prompt}]}]


def cmd_calibrate(a):
    m = load_math()
    os.environ["VLLM_ALEXCT_W8A8_CALIB"] = "1"
    os.environ.pop("VLLM_ALEXCT_W8A8", None)          # record BF16 activations, convert nothing
    # collective_rpc sends the recorder functions below to this run's own workers (local processes only).
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    from vllm import LLM, SamplingParams
    from vllm.model_executor.layers.quantization.alexct_w8a8 import (
        alexct_w8a8_calib_collect,
        alexct_w8a8_calib_reset,
    )

    kwargs = dict(model=a.model, tensor_parallel_size=a.tp, enforce_eager=True, enable_prefix_caching=False,
                  max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, trust_remote_code=True)
    if not a.images:
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    for kv in a.llm_arg:
        k, v = kv.split("=", 1)
        kwargs[k] = json.loads(v)
    llm = LLM(**kwargs)
    counts = llm.collective_rpc(alexct_w8a8_calib_reset)
    print(f"W8A8-CALIB recorders per rank: {counts}", flush=True)
    if not counts or max(counts) == 0:
        sys.exit("no recorder layers: is VLLM_ALEXCT_W8A8_CALIB reaching the workers?")

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    n_text = 0
    if a.calib_file:
        ids = read_corpus(a.calib_file, llm.get_tokenizer())
        chunks = [ids[i:i + a.seq_len] for i in range(0, len(ids) - a.seq_len + 1, a.seq_len)][: a.num_seqs]
        if not chunks:
            sys.exit(f"corpus has {len(ids)} tokens, fewer than one {a.seq_len}-token sequence")
        llm.generate([{"prompt_token_ids": c} for c in chunks], sp, use_tqdm=True)
        n_text = len(chunks)
    n_img = 0
    if a.images:
        msgs = list(image_messages(a.images, a.num_images, a.image_prompt))
        for msg in msgs:                           # one at a time: images differ in size
            llm.chat(msg, sp, use_tqdm=False)
        n_img = len(msgs)

    per_rank = llm.collective_rpc(alexct_w8a8_calib_collect)
    amax = m.merge_amax([{k: v[0] for k, v in r.items()} for r in per_rank])
    tokens = {}
    for r in per_rank:
        for k, (_, t) in r.items():
            tokens[k] = max(tokens.get(k, 0), t)
    unused = sorted(k for k, t in tokens.items() if t == 0)
    for k in unused:                                 # never ran (e.g. vision without images): no entry, no smoothing
        amax.pop(k, None)
    m.save_calib(a.out, amax, model=str(a.model), seq_len=a.seq_len, text_seqs=n_text, images=n_img, tp=a.tp,
                 date=datetime.datetime.now().isoformat(timespec="seconds"),
                 tokens={k: tokens[k] for k in sorted(amax)})
    print(f"W8A8-CALIB-DONE {a.out}: {len(amax)} layers ({len(unused)} never ran, left out), "
          f"{n_text} x {a.seq_len} text tokens, {n_img} images")
    _print_info(m, amax, top=10)


def cmd_merge(a):
    m = load_math()
    parts, metas = [], []
    for p in a.inputs:
        t, meta = m.load_calib(p)
        parts.append(t)
        metas.append({"file": p, **{k: v for k, v in meta.items() if k != "format"}})
    out = m.merge_amax(parts)
    m.save_calib(a.out, out, merged_from=metas)
    print(f"W8A8-MERGE-DONE {a.out}: {len(out)} layers from {len(parts)} files")


def _print_info(m, amax, top=20, group=None):
    rows = []
    for name, t in amax.items():
        g = next((g for g, rx in m.GROUPS.items() if re.search(rx, name)), "other")
        if group and g != group:
            continue
        rows.append((m.outlier_report(t)["ratio"], name, g, t.numel()))
    rows.sort(reverse=True)
    by_group = {}
    for r, _, g, _ in rows:
        by_group.setdefault(g, []).append(r)
    print("group            layers   median max/median   worst")
    for g, rs in sorted(by_group.items()):
        rs_sorted = sorted(rs)
        print(f"{g:16s} {len(rs):6d}   {rs_sorted[len(rs) // 2]:18.1f}   {rs_sorted[-1]:.1f}")
    print(f"\nhardest {min(top, len(rows))} layers (max / median input channel):")
    for r, name, g, k in rows[:top]:
        print(f"  {r:10.1f}  {g:14s} K={k:<6d} {name}")


def cmd_info(a):
    m = load_math()
    amax, meta = m.load_calib(a.file)
    print(f"{a.file}: {len(amax)} layers; " + ", ".join(f"{k}={v}" for k, v in meta.items() if k != "tokens"))
    _print_info(m, amax, a.top, a.group)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--calib-file", action="append", default=[], help=".txt (tokenized), .npy / .json token ids")
    c.add_argument("--num-seqs", type=int, default=128)
    c.add_argument("--seq-len", type=int, default=2048)
    c.add_argument("--tp", type=int, default=2)
    c.add_argument("--max-model-len", type=int, default=4096)
    c.add_argument("--gpu-mem", type=float, default=0.88)
    c.add_argument("--images", default=None, help="directory of images for the vision tower")
    c.add_argument("--num-images", type=int, default=64)
    c.add_argument("--image-prompt", default="Describe this image in detail.")
    c.add_argument("--llm-arg", action="append", default=[], help="extra LLM(...) kwarg, key=json")
    c.set_defaults(fn=cmd_calibrate)
    mg = sub.add_parser("merge")
    mg.add_argument("out")
    mg.add_argument("inputs", nargs="+")
    mg.set_defaults(fn=cmd_merge)
    i = sub.add_parser("info")
    i.add_argument("file")
    i.add_argument("--top", type=int, default=20)
    i.add_argument("--group", default=None)
    i.set_defaults(fn=cmd_info)
    a = ap.parse_args()
    if a.cmd == "calibrate" and not a.calib_file and not a.images:
        ap.error("calibrate needs --calib-file and/or --images")
    a.fn(a)


if __name__ == "__main__":
    main()
