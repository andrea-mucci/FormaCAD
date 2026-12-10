"""Recreate paired shards without replacing conflicting local bytes."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import cache_training as cache, restore_training as restore, verify_aligned


class RestoreTraining(unittest.TestCase):
    def test_scan_label_tolerance_keeps_structure_and_position(self):
        expected = '[["yaw",1.25],["move",10,0,0]]'
        self.assertTrue(
            verify_aligned.same_label('[["yaw",1.250000000001],["move",10,0,0]]', expected)
        )
        self.assertFalse(verify_aligned.same_label('[["yaw",1.25],["move",10.001,0,0]]', expected))
        self.assertFalse(verify_aligned.same_label('[["draft",1.25],["move",10,0,0]]', expected))

    def test_exact_archive_recovery_and_exclusive_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, packed, local = [root / k for k in ("raw", "cache", "local")]
            raw.mkdir()
            packed.mkdir()
            original, compressed = cache.paths(raw, packed, 0)
            depth = np.zeros((64, 2, *cache.SHAPE), dtype="<f4")
            depth[:, 1, ..., 1:7] = -2.25
            mask = depth != 0
            np.savez(
                original,
                program=np.full((64, 2), "[]"),
                center_mm=np.zeros((64, 2, 3)),
                pitch_mm=np.ones((64, 2)),
                mask=mask,
                depth_mm=depth,
                negative_mask=mask,
                negative_depth_mm=-depth,
            )
            digest, _ = cache.build((raw, packed, 0))
            restore.run(packed, local, 0, 64)
            output = local / original.name
            self.assertEqual(restore.digest(output), digest)
            self.assertEqual(
                json.loads((local / "manifest-64.json").read_text()),
                [dict(start=0, sha256=digest.hex())],
            )
            stamp = cache.stamp(output)
            restore.run(packed, local, 0, 64)
            self.assertEqual(stamp, cache.stamp(output))
            output.write_bytes(b"existing")
            with self.assertRaises(ValueError):
                restore.run(packed, local, 0, 64)
            self.assertEqual(output.read_bytes(), b"existing")
            compressed.write_bytes(bytes(1024))
            with self.assertRaises(ValueError):
                restore.restore(compressed, local / "other.npz")
            self.assertFalse((local / "other.npz").exists())
