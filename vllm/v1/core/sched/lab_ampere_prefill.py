# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply an offline-profiled prefill schedule inside vLLM's allocation envelope."""

from bisect import bisect_right
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class PrefillChunkProfile:
    boundaries: tuple[int, ...]
    chunks: tuple[int, ...]
    kv_low_watermark: int
    pressure_chunk: int

    @classmethod
    def load(cls, filename: str, *, max_batch_tokens: int):
        """Read a validated profile once, before accepting requests."""
        data = json.loads(Path(filename).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("prefill profile schema version must be 1")
        alignment = data.get("chunk_alignment", 1)
        if type(alignment) is not int or not 1 <= alignment <= max_batch_tokens:
            raise ValueError("prefill profile requires a valid aligned token envelope")
        rows = data.get("stages")
        if not isinstance(rows, list) or not rows:
            raise ValueError("prefill profile stages must be a non-empty list")

        def chunk(value):
            if (
                type(value) is not int
                or not alignment <= value <= max_batch_tokens
                or value % alignment
            ):
                raise ValueError(
                    "prefill chunk must be aligned and within the configured token envelope"
                )
            return value

        boundaries = []
        chunks = []
        for row in rows:
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError("prefill stages are [computed_tokens, chunk_tokens] pairs")
            boundary, tokens = row
            if (
                type(boundary) is not int
                or (not boundaries and boundary != 0)
                or (boundaries and boundary <= boundaries[-1])
            ):
                raise ValueError("prefill boundaries must start at zero and strictly increase")
            boundaries.append(boundary)
            chunks.append(chunk(tokens))

        low_watermark = data.get("kv_low_watermark_blocks")
        if type(low_watermark) is not int or low_watermark < 0:
            raise ValueError("kv_low_watermark_blocks must be a nonnegative integer")
        pressure_chunk = chunk(data.get("kv_pressure_chunk_tokens"))
        return cls(tuple(boundaries), tuple(chunks), low_watermark, pressure_chunk)

    def cap(self, computed_tokens: int, proposed_tokens: int, free_blocks: int) -> int:
        stage = bisect_right(self.boundaries, computed_tokens) - 1
        limit = self.chunks[stage]
        if free_blocks < self.kv_low_watermark:
            limit = min(limit, self.pressure_chunk)
        return min(proposed_tokens, limit)
