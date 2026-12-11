#!/usr/bin/env python3
"""Run the IQ4_NL CPU oracle and optionally compare an SM86 CUDA build."""

import argparse
import ctypes as ct
import ctypes.util
import math
import random
import struct
import unittest

from iq4nl_paged_reference import (
    BLOCK,
    CODEBOOK,
    PagedIQ4NL,
    pack_block,
    paged_attention,
    qk_i8,
    quantize_query,
    quantize_row,
    unpack_block,
)


def case(head_dim, page_size=5, grid_queries=False):
    rng = random.Random(644)
    pages, kv_heads, q_heads = 3, 2, 6
    shape = pages * page_size * kv_heads
    key, value = (
        b"".join(quantize_row([rng.uniform(-1, 1) for _ in range(head_dim)]) for _ in range(shape))
        for _ in range(2)
    )
    cache = PagedIQ4NL(key, value, pages, page_size, kv_heads, head_dim)
    tables = [(2, 0, 1), (1, 2, 0), (0, 1, 2), (2, 1, 0)]
    positions = [0, page_size + 1, pages * page_size - 2, -1]
    def make_query():
        if grid_queries:
            # Keep CPU and GPU quantization ties out of the SASS-path check.
            return [127 / 256 if i % 32 == 0 else rng.randint(-127, 127) / 256
                    for i in range(head_dim)]
        return [rng.uniform(-0.5, 0.5) for _ in range(head_dim)]

    queries = [[make_query() for _ in range(q_heads)] for _ in tables]
    selected = [(1, -1, 0, -1, -1), (3, 5, 1, 6, -1), (1, 4, 9, 10, 12), (-1,) * 5]
    return queries, cache, tables, positions, selected


def brute_force(fixture, *, sparse, integer):
    """Independent dense softmax over the decoded keys and values."""
    queries, cache, tables, positions, selected = fixture
    outputs, lses = [], []
    for qi, (q_heads, table, pos) in enumerate(zip(queries, tables, positions)):
        logical = [row for row in selected[qi] if 0 <= row <= pos] if sparse else list(range(pos + 1))
        outputs.append([])
        lses.append([])
        for h, query in enumerate(q_heads):
            if integer:
                query = [d * level for d, block in quantize_query(query) for level in block]
            head = h // (len(q_heads) // cache.kv_heads)
            rows = []
            for row in logical:
                page, token = divmod(row, cache.page_size)
                blocks = (cache.blocks(buf, table[page], token, head) for buf in (cache.key, cache.value))
                key, value = [[d * level for d, block in groups for level in block] for groups in blocks]
                rows.append((sum(q * k for q, k in zip(query, key)) / math.sqrt(cache.head_dim), value))
            if not rows:
                outputs[-1].append([0.0] * cache.head_dim)
                lses[-1].append(-math.inf)
                continue
            peak = max(score for score, _ in rows)
            p = [math.exp(score - peak) for score, _ in rows]
            total = sum(p)
            outputs[-1].append([
                sum(probability * val[d] for probability, (_, val) in zip(p, rows)) / total
                for d in range(cache.head_dim)
            ])
            lses[-1].append(peak + math.log(total))
    return outputs, lses


class ReferenceTests(unittest.TestCase):
    def test_ggml_layout_and_exact_signed_levels(self):
        packed = pack_block(tuple(range(16)) + tuple(reversed(range(16))), -0.5)
        self.assertEqual(packed[:2], b"\x00\xb8")
        self.assertEqual(packed[2:], bytes(i | ((15 - i) << 4) for i in range(16)))
        scale, codes = unpack_block(packed)
        self.assertEqual(scale, -0.5)
        self.assertEqual(codes, CODEBOOK + tuple(reversed(CODEBOOK)))
        self.assertEqual(BLOCK.size * 8 / 32, 4.5)

    def test_integer_partials_scale_before_sum(self):
        q = ((0.5, (127,) * 32), (0.125, (127,) * 32))
        k = ((1.0, (-127,) * 32), (4.0, (113,) * 32))
        expected = ((32 * 127 * -127) * 0.5) + ((32 * 127 * 113) * 0.5)
        self.assertEqual(qk_i8(q, k), expected)
        self.assertNotEqual(qk_i8(q, tuple(reversed(k))), expected)

    def test_exact_reconstruction_when_query_fits_its_integer_grid(self):
        row = list(CODEBOOK) * 2 + list(reversed(CODEBOOK)) * 2
        packed = quantize_row(row)
        key = tuple(unpack_block(packed, at) for at in (0, BLOCK.size))
        restored = [d * code for d, block in key for code in block]
        self.assertEqual(row, restored)
        self.assertEqual(qk_i8(quantize_query(row), key), sum(x * x for x in row))

    def test_paged_gqa_causal_with_unaligned_pages_and_split_merge(self):
        for head_dim in (32, 64, 128, 192, 256):
            fixture = case(head_dim)
            queries, cache, tables, positions, selected = fixture
            for sparse in (False, True):
                for integer in (False, True):
                    expected, expected_lse = brute_force(fixture, sparse=sparse, integer=integer)
                    for split in (1, 3, 32):
                        got, lse = paged_attention(
                            queries, cache, tables, positions,
                            selected_rows=selected if sparse else None,
                            integer_qk=integer, split_size=split,
                        )
                        for got_query, expected_query in zip(got, expected):
                            for got_row, expected_row in zip(got_query, expected_query):
                                for a, b in zip(got_row, expected_row):
                                    self.assertAlmostEqual(a, b, places=12)
                        for got_row, expected_row in zip(lse, expected_lse):
                            for a, b in zip(got_row, expected_row):
                                self.assertAlmostEqual(a, b, places=12)

    def test_rejects_nonfinite_and_malformed_inputs(self):
        with self.assertRaises(ValueError):
            quantize_row([math.nan] * 32)
        with self.assertRaises(ValueError):
            pack_block((0,) * 32, math.inf)
        with self.assertRaises(ValueError):
            PagedIQ4NL(b"", b"", 2, 16, 2, 256)
        with self.assertRaises(ValueError):
            quantize_query([0.0] * 31)


def gpu_check(path, runtime):
    """Exercise CPU-to-GPU parity only when a CUDA library is passed explicitly."""
    lib = ct.CDLL(path)
    cuda = ct.CDLL(runtime or ct.util.find_library("cudart") or "libcudart.so")
    ptr, integer = ct.c_void_p, ct.c_int
    cuda.cudaMalloc.argtypes = [ct.POINTER(ptr), ct.c_size_t]
    cuda.cudaMemcpy.argtypes = [ptr, ptr, ct.c_size_t, integer]
    cuda.cudaFree.argtypes = [ptr]
    cuda.cudaGetErrorString.argtypes = [integer]
    cuda.cudaGetErrorString.restype = ct.c_char_p
    lib.launch_iq4nl_paged_dp4a.argtypes = [ptr] * 8 + [integer] * 8 + [ct.c_float, ptr]

    def check(status):
        if status != 0:
            raise RuntimeError(cuda.cudaGetErrorString(status).decode())

    for head_dim in (32, 64, 128, 192, 256):
        for sparse in (False, True):
            queries, cache, tables, positions, selected = case(
                head_dim, page_size=16, grid_queries=True,
            )
            want, want_lse = paged_attention(
                queries, cache, tables, positions, selected_rows=selected if sparse else None,
            )
            q_heads = len(queries[0])
            q = [value for query in queries for head in query for value in head]
            table = [page for row in tables for page in row]
            picks = [row for query_rows in selected for row in query_rows]
            data = [
                struct.pack(f"<{len(q)}f", *q), cache.key, cache.value,
                struct.pack(f"<{len(table)}i", *table), struct.pack(f"<{len(positions)}i", *positions),
                struct.pack(f"<{len(picks)}i", *picks) if sparse else None,
                bytes(len(q) * 4), bytes(len(queries) * q_heads * 4),
            ]
            allocations = []
            try:
                for raw in data:
                    device = ptr()
                    if raw is not None:
                        check(cuda.cudaMalloc(ct.byref(device), len(raw)))
                        allocations.append(device)
                        check(cuda.cudaMemcpy(device, ct.create_string_buffer(raw), len(raw), 1))
                    else:
                        allocations.append(device)
                check(lib.launch_iq4nl_paged_dp4a(
                    *allocations, len(queries), q_heads, cache.kv_heads, head_dim,
                    cache.pages, cache.page_size, len(tables[0]), len(selected[0]),
                    1 / math.sqrt(head_dim), None,
                ))
                for output, expected in (
                    (6, [value for query in want for row in query for value in row]),
                    (7, [v for row in want_lse for v in row]),
                ):
                    result = ct.create_string_buffer(len(expected) * 4)
                    check(cuda.cudaMemcpy(result, allocations[output], len(expected) * 4, 2))
                    for a, b in zip(struct.unpack(f"<{len(expected)}f", result.raw), expected):
                        if not math.isclose(a, b, rel_tol=5e-5, abs_tol=5e-6):
                            raise AssertionError((head_dim, sparse, output, a, b))
            finally:
                for device in allocations:
                    if device:
                        cuda.cudaFree(device)
    print("CUDA parity passed for dense and sparse GQA at five head dimensions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-lib")
    parser.add_argument("--cuda-runtime")
    options = parser.parse_args()
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(ReferenceTests)
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise SystemExit(1)
    if options.cuda_lib:
        gpu_check(options.cuda_lib, options.cuda_runtime)
