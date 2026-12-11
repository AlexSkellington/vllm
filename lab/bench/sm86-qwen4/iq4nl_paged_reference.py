#!/usr/bin/env python3
"""Dependency-free oracle for IQ4_NL paged attention and split-K merging."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, fsum, inf, isfinite, log, sqrt
from struct import Struct


GROUP = 32
BLOCK = Struct("<e16s")
CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
MIDPOINTS = tuple((left + right) / 2 for left, right in zip(CODEBOOK, CODEBOOK[1:]))


def pack_block(codes: Sequence[int], scale: float) -> bytes:
    """Write a little-endian FP16 scale and sixteen split-half nibbles."""
    if len(codes) != GROUP or any(not 0 <= code < 16 for code in codes):
        raise ValueError("expected 32 four-bit codebook indices")
    if not isfinite(scale):
        raise ValueError("scale must be finite")
    return BLOCK.pack(scale, bytes(lo | (hi << 4) for lo, hi in zip(codes[:16], codes[16:])))


def unpack_block(data: bytes, offset: int = 0) -> tuple[float, tuple[int, ...]]:
    """Read one GGML-compatible block and expand its exact signed codebook."""
    scale, payload = BLOCK.unpack_from(data, offset)
    if not isfinite(scale):
        raise ValueError("invalid IQ4_NL block scale")
    return scale, tuple(CODEBOOK[byte & 15] for byte in payload) + tuple(
        CODEBOOK[byte >> 4] for byte in payload
    )


def quantize_row(row: Sequence[float]) -> bytes:
    """Encode finite values with GGML's signed initial scale and weighted fit.

    The oracle uses Python arithmetic for that fit. Existing GGML cache bytes
    can be used directly for comparisons that require identical input codes.
    """
    if not row or len(row) % GROUP or not all(map(isfinite, row)):
        raise ValueError("expected a finite row with a nonzero multiple of 32 values")
    output = bytearray()
    for start in range(0, len(row), GROUP):
        group = row[start : start + GROUP]
        signed_max = max(group, key=abs)
        if abs(signed_max) < 1e-15:
            output.extend(pack_block((0,) * GROUP, 0.0))
            continue
        initial = signed_max / CODEBOOK[0]
        codes = tuple(bisect_right(MIDPOINTS, value / initial) for value in group)
        levels = tuple(CODEBOOK[code] for code in codes)
        cross = fsum(value**3 * level for value, level in zip(group, levels))
        energy = fsum((value * level) ** 2 for value, level in zip(group, levels))
        output.extend(pack_block(codes, cross / energy))
    return bytes(output)


def quantize_query(q: Sequence[float]) -> tuple[tuple[float, tuple[int, ...]], ...]:
    """Use one symmetric INT8 query scale per dimension group."""
    if not q or len(q) % GROUP or not all(map(isfinite, q)):
        raise ValueError("expected a finite query with a nonzero multiple of 32 values")
    blocks = []
    for start in range(0, len(q), GROUP):
        group = q[start : start + GROUP]
        scale = max(map(abs, group)) / 127
        quantized = tuple(round(value / scale) for value in group) if scale else (0,) * GROUP
        blocks.append((scale, quantized))
    return tuple(blocks)


def qk_i8(
    q_blocks: Sequence[tuple[float, Sequence[int]]],
    k_blocks: Sequence[tuple[float, Sequence[int]]],
) -> float:
    """Apply each pair of scales before summing the signed integer dots."""
    return fsum(
        sum(q * k for q, k in zip(q_values, k_values)) * q_scale * k_scale
        for (q_scale, q_values), (k_scale, k_values) in zip(q_blocks, k_blocks, strict=True)
    )


@dataclass(frozen=True)
class PagedIQ4NL:
    """K and V each use [physical page, page token, KV head, group, 18 bytes]."""

    key: bytes
    value: bytes
    pages: int
    page_size: int
    kv_heads: int
    head_dim: int

    def __post_init__(self):
        if min(self.pages, self.page_size, self.kv_heads, self.head_dim) <= 0:
            raise ValueError("cache dimensions must be positive")
        if self.head_dim % GROUP:
            raise ValueError("IQ4_NL head_dim must be divisible by 32")
        cache_size = self.pages * self.page_size * self.kv_heads * self.row_size
        if len(self.key) != cache_size or len(self.value) != cache_size:
            raise ValueError("incorrect packed cache size")

    @property
    def row_size(self) -> int:
        return self.head_dim // GROUP * BLOCK.size

    def blocks(self, data: bytes, page: int, token: int, head: int):
        if not (0 <= page < self.pages and 0 <= token < self.page_size and 0 <= head < self.kv_heads):
            raise ValueError("cache slot out of bounds")
        offset = ((page * self.page_size + token) * self.kv_heads + head) * self.row_size
        return tuple(
            unpack_block(data, index)
            for index in range(offset, offset + self.row_size, BLOCK.size)
        )


@dataclass
class _SoftmaxSum:
    output: list[float]
    maximum: float = -inf
    weight: float = 0.0

    def add(self, score: float, values: Sequence[float]):
        highest = max(self.maximum, score)
        old = exp(self.maximum - highest)
        new = exp(score - highest)
        self.output = [old * left + new * right for left, right in zip(self.output, values)]
        self.maximum = highest
        self.weight = self.weight * old + new

    def merge(self, part):
        if part.weight == 0:
            return
        highest = max(self.maximum, part.maximum)
        old = exp(self.maximum - highest)
        new = exp(part.maximum - highest)
        self.output = [old * left + new * right for left, right in zip(self.output, part.output)]
        self.maximum = highest
        self.weight = self.weight * old + part.weight * new

    def normalize(self) -> tuple[list[float], float]:
        if self.weight == 0:
            return self.output, -inf
        return [value / self.weight for value in self.output], self.maximum + log(self.weight)


def paged_attention(
    queries: Sequence[Sequence[Sequence[float]]],
    cache: PagedIQ4NL,
    page_tables: Sequence[Sequence[int]],
    positions: Sequence[int],
    *,
    selected_rows: Sequence[Sequence[int]] | None = None,
    integer_qk: bool = True,
    split_size: int = 128,
    scale: float | None = None,
) -> tuple[list[list[list[float]]], list[list[float]]]:
    """Return output and log-sum-exp for [query, GQA head, dimension].

    The page table and absolute causal position are supplied per query. A
    sparse caller can pass unique logical rows with optional -1 padding.
    GQA maps contiguous query-head groups to one KV head.
    """
    if split_size <= 0:
        raise ValueError("split_size must be positive")
    if len(queries) != len(page_tables) or len(queries) != len(positions):
        raise ValueError("expected one position and page table per query")
    if selected_rows is not None and len(selected_rows) != len(queries):
        raise ValueError("expected one sparse row list per query")
    softmax_scale = scale if scale is not None else 1 / sqrt(cache.head_dim)
    if not isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("softmax scale must be finite and positive")

    outputs, lses = [], []
    for index, (q_heads, table, position) in enumerate(zip(queries, page_tables, positions)):
        if not q_heads or len(q_heads) % cache.kv_heads:
            raise ValueError("query-head count must be a positive multiple of KV heads")
        if position < -1 or position >= len(table) * cache.page_size:
            raise ValueError("position outside the page table")
        rows = range(position + 1) if selected_rows is None else tuple(
            row for row in selected_rows[index] if 0 <= row <= position
        )
        if selected_rows is not None and len(rows) != len(set(rows)):
            raise ValueError("sparse rows must be unique")
        slots = [divmod(row, cache.page_size) for row in rows]
        outputs.append([])
        lses.append([])
        for head, query in enumerate(q_heads):
            if len(query) != cache.head_dim or not all(map(isfinite, query)):
                raise ValueError("invalid query dimensions or nonfinite values")
            kv_head = head // (len(q_heads) // cache.kv_heads)
            q_blocks = quantize_query(query) if integer_qk else None
            total = _SoftmaxSum([0.0] * cache.head_dim)
            for start in range(0, len(slots), split_size):
                partial = _SoftmaxSum([0.0] * cache.head_dim)
                for logical_page, token in slots[start : start + split_size]:
                    page = table[logical_page]
                    keys = cache.blocks(cache.key, page, token, kv_head)
                    vals = cache.blocks(cache.value, page, token, kv_head)
                    if q_blocks is not None:
                        score = qk_i8(q_blocks, keys)
                    else:
                        key = (factor * code for factor, block in keys for code in block)
                        score = fsum(a * b for a, b in zip(query, key))
                    value = [factor * code for factor, block in vals for code in block]
                    partial.add(score * softmax_scale, value)
                total.merge(partial)
            out, lse = total.normalize()
            outputs[-1].append(out)
            lses[-1].append(lse)
    return outputs, lses
