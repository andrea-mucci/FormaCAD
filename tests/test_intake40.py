import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cadbench import intake40 as m
from cadbench.intake38 import betti


def euler(mask):
    a, b, c = betti(mask)
    return a - b + c


class RefinementRisk(unittest.TestCase):
    def test_every_flip_against_global_recount(self):
        rng = np.random.default_rng(40)
        for shape in [(1, 1, 1), (2, 3, 4), (5, 4, 3)]:
            for p in (0.0, 0.35, 0.8, 1.0):
                mask = rng.random(shape) < p
                before = euler(mask)
                delta = m.flip_delta(mask)
                for i in np.ndindex(shape):
                    changed = mask.copy()
                    changed[i] ^= True
                    self.assertEqual(delta[i], euler(changed) - before)

    def test_hidden_bridge_and_cavity(self):
        coarse = np.zeros((4,) * 3, bool)
        fine = np.zeros((8,) * 3, bool)
        fine[3, 3, 2:5] = True
        missing, excess, counts = m.sensitive(coarse, m.prev.pack(fine))
        self.assertEqual(counts["errors"], 3)
        self.assertEqual(counts["outside_boundary"], 1)
        np.testing.assert_array_equal(np.argwhere(m.prev.unpack(missing)), [[3, 3, 3]])
        self.assertFalse(excess.any())
        fine[:] = True
        fine[4, 4, 4] = False
        missing, excess, counts = m.sensitive(~coarse, m.prev.pack(fine))
        self.assertFalse(missing.any())
        self.assertEqual(counts["excess_material"], 1)
        np.testing.assert_array_equal(np.argwhere(m.prev.unpack(excess)), [[4, 4, 4]])

    def test_role_digest_and_atomic_export(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            file = d / "grid.npz"
            np.savez(
                file,
                coarse=np.zeros((32,) * 3, bool),
                children64=np.zeros((32,) * 3, np.uint8),
                children128=np.zeros((64,) * 3, np.uint8),
            )
            meta = dict(
                schema="formacad.private.children39.v1",
                role="evaluation_only",
                supervision_only=True,
                redistribution="deny",
                weight_release="deny",
                policy="policy",
                credits="credit",
                index="index",
                rows=[
                    dict(geometry="key", file=file.name, sha256=m.prev.digest(file), license="MIT")
                ],
            )
            manifest = d / "manifest.json"
            m.o.write(manifest, meta)
            digest = m.prev.digest(manifest)
            output = d / "export"
            for sha, role in [(digest, "training"), ("bad", "evaluation_only")]:
                with self.assertRaises(ValueError):
                    m.build(d, sha, role, output)
                self.assertFalse(output.exists())
            self.assertEqual(m.build(d, digest, "evaluation_only", output), 1)
            report = json.loads((output / "manifest.json").read_bytes())
            self.assertTrue(report["supervision_only"])
            self.assertEqual(report["labels"], digest)
            self.assertEqual(report["rows"][0]["counts"]["128"]["parents"], 0)
            file.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed child"):
                m.build(d, digest, "evaluation_only", d / "other")
            self.assertFalse((d / "other").exists())
