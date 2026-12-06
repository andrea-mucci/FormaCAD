import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadbench import catalog28, intake30 as c
from tests.test_catalog28 import candidate, glb


class NaturalScans(unittest.TestCase):
    def test_collection_requires_explicit_review(self):
        r = candidate(glb())
        r["record"]["content"]["indexedStructured"]["tax_class"] = ["Asteroidea"]
        with self.assertRaisesRegex(ValueError, "unsupported collection"):
            catalog28.authorize(r)
        r["collection"] = "natural30"
        catalog28.authorize(r)
        for update in (dict(collection="unknown"), dict(role="test"), dict(rights_checked=False)):
            with self.assertRaises(ValueError):
                catalog28.authorize(dict(r, **update))
        r["record"]["content"]["descriptiveNonRepeating"]["online_media"]["media"][0]["usage"][
            "access"
        ] = "unknown"
        with self.assertRaisesRegex(ValueError, "CC0"):
            catalog28.authorize(r)


class Bridges(unittest.TestCase):
    def test_replay_and_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.jsonl"
            c.dataset(path, 4, 2)
            with self.assertRaises(FileExistsError):
                c.dataset(path, 1, 1)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["genus"] for r in rows], list(range(6)))
            self.assertEqual([r["split"] for r in rows], ["train"] * 4 + ["test"] * 2)
            for row in rows:
                self.assertEqual(c.record(row["index"], row["split"] == "test"), row)
                mesh = c.mesh(row["recipe"])
                self.assertEqual(c.surface.inspect(mesh)[0], row["mesh"])

    def test_edit_and_export(self):
        r = c.recipe(3)
        a = c.surface.inspect(c.mesh(r))[0]
        edited = dict(r, skin_ratio=0.29)
        b = c.surface.inspect(c.mesh(edited))[0]
        self.assertGreater(b["volume_mm3"], a["volume_mm3"])
        self.assertEqual(a["faces"], b["faces"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "part"
            c.export(edited, out)
            self.assertEqual(json.loads((out / "recipe.json").read_text()), edited)
            t = c.surface.read_mesh((out / "part.stl").read_bytes(), ".stl")
            self.assertEqual(c.surface.inspect(t)[0]["faces"], b["faces"])
            np.testing.assert_allclose(t, c.mesh(edited), rtol=1e-6)
            with np.load(out / "observations.npz", allow_pickle=False) as z:
                self.assertEqual(z["points_mm"].shape, (2048, 3))

    def test_reject_bad_edits(self):
        for change in (
            dict(tunnels=True),
            dict(tunnels=6),
            dict(aperture=1),
            dict(phase=np.nan),
            dict(rotation=[1, 2]),
            dict(units="m"),
        ):
            with self.assertRaises(ValueError):
                c.mesh(dict(c.recipe(0), **change))
