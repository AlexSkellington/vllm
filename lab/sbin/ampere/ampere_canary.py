#!/usr/bin/env python3
"""AS1 SM86 workload and release criteria for the venv A/B runner."""

import concurrent.futures
import gzip
import hashlib
import json
import math
import re
import statistics
import struct
import threading
import time
import urllib.request
import uuid
from pathlib import Path


FIXTURES = Path('/opt/vllm/ampere-canary')
MIN_KV_TOKENS = 524_288
ROUTES = ('lab INT8 IPC all-reduce active for prefill', 'decode_backend=flashinfer-native',
          'kv_cache_dtype=torch.float8_e4m3fn', 'arch=sm86',
          'Using HummingLinearKernel W5A8 for packed integer linear layers')
SHORT_LENGTHS = (560, 2_000)
GREEDY_CASES = ('reference', 'records', 'warm_16k',
                *(f'cold_{length}' for length in SHORT_LENGTHS))
LIMITS = {
    'single_tok_s': (0.94, True), 'pair_aggregate_tok_s': (0.92, True),
    'acceptance': (0.90, True), 'short_prefill_s': (1.12, False),
    'cold_64k_s': (1.06, False),
    'cold_200k_s': (1.06, False), 'warm_200k_ttft_s': (1.20, False),
    'warm_200k_single_tps': (0.94, True), 'warm_200k_pair_tps': (0.92, True),
    'warm_16k_ttft_s': (1.12, False),
}


def read_fixtures(model):
    manifest = json.loads((FIXTURES / 'checkpoints-manifest.json').read_text())
    if model != manifest['model']:
        raise RuntimeError('Canary fixture model differs from the served model')
    result = {}
    for name in ('reference', 'records'):
        entry = manifest['fixtures'][name]
        payload = gzip.decompress((FIXTURES / f'{name}.u32le.gz').read_bytes())
        if hashlib.sha256(payload).hexdigest() != entry['sha256_u32le']:
            raise RuntimeError(f'Invalid {name} canary fixture checksum')
        tokens = [token for token, in struct.iter_unpack('<I', payload)]
        if len(tokens) < 200_000:
            raise RuntimeError(f'Incomplete {name} canary fixture')
        result[name] = tokens
    return result


def capacity(log):
    missing = [route for route in ROUTES if route not in log]
    if missing:
        raise RuntimeError(f'Missing SM86 backend evidence: {missing}')
    matches = re.findall(r'GPU KV cache size: ([\d,]+) tokens', log)
    if not matches:
        raise RuntimeError('Missing GPU KV capacity')
    tokens = int(matches[-1].replace(',', ''))
    if tokens < MIN_KV_TOKENS:
        raise RuntimeError(f'KV capacity {tokens} below {MIN_KV_TOKENS}')
    return tokens


def stream(engine, model, prompt, salt, generated, temperature):
    body = {'model': model, 'prompt': prompt, 'cache_salt': salt,
            'max_tokens': generated, 'temperature': temperature, 'seed': 71,
            'ignore_eos': True, 'stream': True,
            'stream_options': {'include_usage': True, 'continuous_usage_stats': True}}
    request = urllib.request.Request(engine + '/v1/completions', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
    start = time.monotonic()
    first = last = usage = None
    first_count = count = 0
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b'data: {'):
                continue
            event = json.loads(line[6:])
            usage = event.get('usage') or usage
            for choice in event['choices']:
                digest.update(choice.get('text', '').encode())
            if usage and usage['completion_tokens'] > count:
                count = usage['completion_tokens']
                last = time.monotonic()
                if first is None:
                    first, first_count = last, count
    if not usage or count != generated or usage['prompt_tokens'] != len(prompt):
        raise RuntimeError(f'Incomplete canary stream: {usage}')
    cached = usage.get('prompt_tokens_details', {}).get('cached_tokens')
    if not isinstance(cached, int) or not 0 <= cached <= len(prompt):
        raise RuntimeError('Invalid canary prefix-cache usage')
    return first - start, first, last, count - first_count, cached, digest.hexdigest()


def long_context(engine, model, fixtures):
    def request(name, length, salt, tokens=1, temperature=0.0):
        return stream(engine, model, fixtures[name][:length], salt, tokens, temperature)

    salts = {name: uuid.uuid4().hex for name in fixtures}
    short = {length: [request('reference', length, uuid.uuid4().hex, 32)
                      for _ in range(3)] for length in SHORT_LENGTHS}
    greedy = {f'cold_{length}': sorted({row[5] for row in rows})
              for length, rows in short.items()}
    short_rows = [row for rows in short.values() for row in rows]
    prefix_salt = uuid.uuid4().hex
    request('reference', 16_384, prefix_salt)
    warm_short = request('reference', 16_400, prefix_salt, 32)
    if warm_short[4] < 16_000:
        raise RuntimeError('Invalid warm 16K canary cache usage')
    greedy['warm_16k'] = [warm_short[5]]
    cold64 = request('records', 65_536, uuid.uuid4().hex)
    cold200 = request('reference', 200_000, salts['reference'])
    cold_records = request('records', 200_000, salts['records'])
    if any(row[4] for row in (*short_rows, cold64, cold200, cold_records)):
        raise RuntimeError('Cold canary hit a cached prefix')

    singles, pairs, warm_first = [], [], []
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for name in fixtures:
            for temperature in (0.0, 0.6):
                row = request(name, 200_000, salts[name], 192, temperature)
                if row[4] < 198_000 or row[2] <= row[1]:
                    raise RuntimeError('Invalid warm single-session canary')
                warm_first.append(row[0])
                singles.append(row[3] / (row[2] - row[1]))
                if temperature == 0:
                    greedy[name] = [row[5]]
        for greedy_name in fixtures:
            barrier = threading.Barrier(2, timeout=10)

            def match(name):
                barrier.wait()
                return request(name, 200_000, salts[name], 192,
                               0.0 if name == greedy_name else 0.6)

            rows = list(pool.map(match, fixtures))
            if any(row[4] < 198_000 or row[2] <= row[1] for row in rows):
                raise RuntimeError('Invalid warm two-session canary')
            pairs.append(sum(row[3] for row in rows) /
                         (max(row[2] for row in rows) - min(row[1] for row in rows)))
    return {'short_prefill_s': statistics.median(row[0] for row in short_rows),
            'warm_16k_ttft_s': warm_short[0],
            'cold_64k_s': cold64[0],
            'cold_200k_s': statistics.mean((cold200[0], cold_records[0])),
            'warm_200k_ttft_s': statistics.median(warm_first),
            'warm_200k_single_tps': statistics.median(singles),
            'warm_200k_pair_tps': statistics.median(pairs), 'greedy': greedy}


def evaluate(legs):
    control = [legs[key] for key in ('A1', 'A2')]
    candidate = [legs[key] for key in ('B1', 'B2')]
    failures, ratios = [], {}
    for key, (limit, higher_is_better) in LIMITS.items():
        values = [row[key] for row in control + candidate]
        if not all(math.isfinite(value) and value > 0 for value in values):
            failures.append(f'{key}: invalid measurements')
            continue
        ratio = statistics.mean(values[2:]) / statistics.mean(values[:2])
        ratios[key] = ratio
        if (ratio < limit if higher_is_better else ratio > limit):
            failures.append(f'{key}: candidate/control {ratio:.3f}, limit {limit:.3f}')
    for row in control + candidate:
        if row['capacity'] < MIN_KV_TOKENS:
            failures.append(f"KV capacity {row['capacity']} below {MIN_KV_TOKENS}")
    for name in GREEDY_CASES:
        baseline = {output for row in control for output in row['greedy'][name]}
        if not all(row['greedy'][name] and set(row['greedy'][name]) <= baseline
                   for row in candidate):
            failures.append(f'{name}: greedy output changed or missing')
    return {'passed': not failures, 'failures': failures, 'ratios': ratios}
