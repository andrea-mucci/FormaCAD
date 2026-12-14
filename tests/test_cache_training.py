"""Lossless cache parity, input binding, corruption and incremental publication."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import cache_training as cache, train_detail, train_specialist


class CachedTraining(unittest.TestCase):
    def test_exact_paired_batch_and_fail_closed_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "source", root / "cache"
            source.mkdir()
            output.mkdir()
            raw, target = cache.paths(source, output, 0)

            def code(x):
                return json.dumps(
                    [
                        ["box", 40.0, 50.0, 30.0],
                        ["blind", "top", x, 0.0, 4.0, 5.0],
                        ["move", 1.0, 2.0, 3.0],
                    ]
                )

            # Distinct signed values on all axes, including a negative zero,
            # exercise modulo overflow and row-boundary restoration.
            shape = (64, 2, *cache.SHAPE)
            depth = np.zeros(shape, dtype="<f4")
            depth[..., 0] = np.arange(128, dtype="<f4") - 64
            depth[:, 1, ..., 1:5] = -0.0
            depth[:, 1, ..., 5:7] = -3.25
            mask = depth != 0
            np.savez(
                raw,
                program=np.array([[code(1.0), code(2.0)]] * 64),
                pitch_mm=np.ones((64, 2)),
                center_mm=np.arange(384, dtype=float).reshape(64, 2, 3),
                depth_mm=depth,
                negative_depth_mm=-depth,
                mask=mask,
                negative_mask=mask,
            )
            digest, size = cache.build((source, output, 0))
            self.assertLess(size, raw.stat().st_size)
            stamp = cache.stamp(target)
            self.assertEqual(cache.build((source, output, 0)), (digest, size))
            self.assertEqual(stamp, cache.stamp(target))
            self.assertEqual(list(output.iterdir()), [target])
            manifest = source / "manifest-64.json"
            manifest.write_text(json.dumps([dict(start=0, sha256=digest.hex())]))
            expected, original = train_detail.training.binding(source, 64, derive=True)
            actual, stamps = cache.binding(source, output, 64, False)
            self.assertEqual(expected, actual)
            self.assertEqual((actual, stamps), cache.binding(source, output, 64, True))
            args = 64, 5900, 64, 0, 0, False
            direct = train_detail.Batches(source, original, *args)[0]
            cached = train_detail.Batches(source, stamps, *args, cache_dir=output)[0]
            portable_digest, portable_stamps = cache.binding(output, output, 64, True)
            self.assertEqual(portable_digest, expected)
            choices = np.arange(64) % 2
            # The specialist consumes a portable cache whose original host stamp
            # need not exist on this machine. Both content hashes are required.
            sample = train_specialist.read_shard(root, 0, False, digest.hex(), choices)
            np.testing.assert_array_equal(sample["depth_mm"], depth[np.arange(64), choices])
            with self.assertRaises(ValueError):
                train_specialist.read_shard(root, 0, False, "0" * 64, choices)
            portable = train_detail.Batches(output, portable_stamps, *args, cache_dir=output)[0]
            self.assertEqual(portable[1:], cached[1:])
            for a, b in zip(portable[0], cached[0], strict=True):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(direct[1:], cached[1:])
            for a, b in zip(direct[0], cached[0], strict=True):
                self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
                self.assertTrue(np.array_equal(a.view("u1"), b.view("u1")))
            manifest.write_text(json.dumps([dict(start=0, sha256="0" * 64)]))
            with self.assertRaises(ValueError):
                cache.binding(source, output, 64, False)
            content = target.read_bytes()
            target.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
            with self.assertRaises(ValueError):
                cache.binding(source, output, 64, True)
            with self.assertRaises(ValueError):
                cache.load(source, output, 0, stamps[0], np.zeros(64, dtype=int))
            with self.assertRaises(ValueError):
                train_specialist.read_shard(root, 0, False, digest.hex(), choices)
            target.write_bytes(content)
            with raw.open("ab") as stream:
                stream.write(b"x")
            with self.assertRaises(ValueError):
                cache.build((source, output, 0))
