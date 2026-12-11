"""Pure selector regression checks, with no CUDA or serving dependency."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vllm.v1.core.sched.lab_ampere_prefill import PrefillChunkProfile


class PrefillChunkProfileTest(unittest.TestCase):
    def make(self, changes=None):
        document = {
            "version": 1,
            "chunk_alignment": 16,
            "stages": [[0, 2048], [32768, 4096], [65536, 1024], [196608, 2048]],
            "kv_low_watermark_blocks": 128,
            "kv_pressure_chunk_tokens": 512,
        }
        document.update(changes or {})
        with TemporaryDirectory() as root:
            path = Path(root) / "profile.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            return PrefillChunkProfile.load(path, max_batch_tokens=4096)

    def test_increases_and_decreases_at_context_boundaries(self):
        profile = self.make()
        computed = [0, 32767, 32768, 65535, 65536, 196608, 240000]
        got = [profile.cap(position, 4096, 128) for position in computed]
        self.assertEqual(got, [2048, 2048, 4096, 4096, 1024, 2048, 2048])

    def test_respects_remaining_and_real_kv_pressure(self):
        profile = self.make()
        self.assertEqual(profile.cap(32768, 4096, 127), 512)
        self.assertEqual(profile.cap(32768, 278, 127), 278)
        self.assertEqual(profile.cap(65536, 4096, 129), 1024)

    def test_rejects_unsafe_or_ambiguous_configs(self):
        invalid = [
            {"stages": [[8, 2048]]},
            {"stages": [[0, 2048], [0, 4096]]},
            {"stages": [[0, 4097]]},
            {"stages": [[0, 1]]},
            {"stages": [[0, True]]},
            {"stages": []},
            {"kv_pressure_chunk_tokens": 0},
            {"chunk_alignment": 2112},
            {"kv_low_watermark_blocks": -1},
            {"version": 2},
        ]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.make(changes)

    def test_profile_buckets_are_independent_of_paged_cache_geometry(self):
        profile = self.make({"chunk_alignment": 1, "stages": [[0, 2048], [14000, 4096]]})
        self.assertEqual(profile.cap(13999, 4096, 256), 2048)
        self.assertEqual(profile.cap(14000, 4096, 256), 4096)


if __name__ == "__main__":
    unittest.main()
