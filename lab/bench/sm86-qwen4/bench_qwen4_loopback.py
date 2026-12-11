"""Run paired, single-user synthetic fixtures against the isolated AS1 canary."""

import argparse
import json
import random
import statistics
import time
import uuid
from urllib.request import Request, urlopen


BASE = "http://127.0.0.1:18200"
MODEL = "Qwen4-35B-A3B-AS1-Canary"


def sample(context, seed, output=64):
    rng = random.Random(seed)
    ids = [rng.randrange(1000, 12000) for _ in range(context)]
    body = {
        "model": MODEL, "prompt": ids, "max_tokens": output, "min_tokens": output,
        "ignore_eos": True, "seed": seed, "temperature": 0, "stream": True,
        "cache_salt": uuid.uuid4().hex,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    req = Request(BASE + "/v1/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = None
    count = first_count = 0
    done = False
    with urlopen(req, timeout=100) as response:
        for raw in response:
            line = raw.decode().strip()
            if line == "data: [DONE]":
                done = True
                break
            if not line.startswith("data: "):
                continue
            value = json.loads(line[6:])
            if usage := value.get("usage"):
                assert usage.get("prompt_tokens") == context
                new_count = usage.get("completion_tokens", count)
                if new_count > count:
                    last = time.perf_counter()
                    count = new_count
                    if first is None:
                        first = last
                        first_count = count
    assert done and count == output and first is not None and last > first
    return {
        "prompt_tokens": context, "seed": seed, "ttft_s": first - start,
        "prompt_tokens_per_ttft_s": context / (first - start),
        "completion_tokens": count, "decode_tps": (count - first_count) / (last - first),
        "first_stream_chunk_tokens": first_count,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm")
    p.add_argument("--contexts", type=int, nargs="+", default=[4096, 8192, 16384, 32000])
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    sample(512, 91, 32)
    for context in args.contexts:
        results = [sample(context, 404 + repeat) for repeat in range(args.repeats)]
        summary = {k: statistics.median(row[k] for row in results)
                   for k in ("ttft_s", "prompt_tokens_per_ttft_s", "decode_tps")}
        print(json.dumps({"arm": args.arm, "context": context, "trials": results,
                          "medians": summary}), flush=True)
