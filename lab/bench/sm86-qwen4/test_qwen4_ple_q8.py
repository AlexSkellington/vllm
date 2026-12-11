import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import qwen4_ple_q8 as q8


def bf16_words(values):
    words = values.astype(np.float32).view(np.uint32)
    return (words >> 16).astype("<u2")


class Q8SidecarTests(unittest.TestCase):
    def test_q8_matches_reference_including_ties_and_zeros(self):
        values = np.zeros((3, q8.DIM), dtype=np.float32)
        values[1, :8] = (127, -127, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5)
        values[2] = np.random.default_rng(86).normal(size=q8.DIM)
        values = q8.bf16_as_float(bf16_words(values))
        packed = q8.encode_rows(values)
        self.assertEqual(packed.dtype.itemsize, 34)
        self.assertEqual(packed[1, 0]["codes"][:8].tolist(), [127, -127, 1, -1, 2, -2, 3, -3])
        self.assertEqual(packed[0].tobytes(), b"\x00" * q8.ROW_BYTES)
        for row, encoded in zip(values, packed):
            self.assertEqual(q8.encode_reference(row), encoded.tobytes())
        self.assertRaises(ValueError, q8.encode_rows, np.full((1, q8.DIM), np.nan))

    def test_end_to_end_chunked_build_shard_boundary_and_tamper_check(self):
        rng = np.random.default_rng(17)
        words = bf16_words(rng.normal(size=(8, q8.DIM)))
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source_file = root / "model.safetensors"
            payload_bytes = words[:4].nbytes
            tensors = [
                f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
                for i in range(2)
            ]
            header = json.dumps({
                t: {"dtype": "BF16", "shape": [4, q8.DIM],
                    "data_offsets": [i * payload_bytes, (i + 1) * payload_bytes]}
                for i, t in enumerate(tensors)
            }).encode("utf-8")
            source_file.write_bytes(struct.pack("<Q", len(header)) + header + words.tobytes())
            _, offset, _ = q8.safetensors_header(source_file)
            sources = [q8.TensorSource(i, t, source_file, offset + i * payload_bytes, 4)
                       for i, t in enumerate(tensors)]
            sidecar = root / "q8"
            with patch.object(q8, "checkpoint_sources", return_value=sources):
                with redirect_stdout(io.StringIO()):
                    manifest = q8.build(root, sidecar, chunk_rows=3)
                self.assertEqual(manifest["bytes"], 8 * q8.ROW_BYTES)
                receipt = q8.verify(root, sidecar, rows_per_tensor=12)
                self.assertEqual(receipt["checked_rows"], 8)
                with self.assertRaises(FileExistsError):
                    q8.build(root, sidecar, chunk_rows=3)
                table = q8.HostQ8Table(sidecar)
                ids = np.asarray([[4, 3], [7, 0], [3, 4]])
                full = q8.decode_rows(q8.encode_rows(q8.bf16_as_float(words)))
                np.testing.assert_array_equal(table.gather(ids), full[ids])
                with self.assertRaises(IndexError):
                    table.gather(np.asarray([0, 8]))
                with self.assertRaises(ValueError):
                    table.gather([0.5])
                del table
                file = sidecar / "shard_001.q8_0"
                with file.open("r+b") as stream:
                    original = stream.read(1)
                    stream.seek(0)
                    stream.write(bytes([original[0] ^ 1]))
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    q8.verify(root, sidecar, rows_per_tensor=4)


if __name__ == "__main__":
    unittest.main()
