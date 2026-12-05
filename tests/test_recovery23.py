import unittest
from pathlib import Path
import tempfile

import cadquery as cq

from cadbench import benchmark23 as b, cards20, loft19_eval, recovery23 as r, writers23 as w


class Recovery(unittest.TestCase):
    def test_select(self):
        self.assertIsNone(r.select({"layers": {"iou": 0.99, "genus": 0}}, 1))
        self.assertIsNone(r.select({"loft": {"iou": 0.64, "genus": 1}}, 1))
        self.assertEqual(
            r.select(dict.fromkeys(("layers", "loft"), dict(iou=0.65, genus=1)), 1), "loft"
        )

    def test_three_tunnels(self):
        s = (
            cq.Workplane()
            .box(30, 18, 10)
            .faces(">Z")
            .workplane()
            .pushPoints([(-8, 0), (0, 0), (8, 0)])
            .rect(4, 6)
            .cutThruAll()
        )
        t = loft19_eval.triangles(s.val())
        self.assertEqual(r.source_genus(t), 3)
        with tempfile.TemporaryDirectory() as d:
            report, meshes = r.recover(t, Path(d) / "out")
            self.assertEqual(report["candidate"], "layers")
            self.assertAlmostEqual(loft19_eval.compare(t, meshes, 32)["layers"]["iou"], 1)

    def test_coverage(self):
        rows = [
            dict(
                project="a", decision=dict(candidate=None, source_genus=1, candidates={}), audit={}
            ),
            dict(
                project="b",
                decision=dict(
                    candidate="layers", source_genus=0, candidates=dict(layers=dict(genus=0))
                ),
                audit=dict(layers=dict(iou=0.8)),
            ),
        ]
        self.assertEqual(b.summarize(rows)["selected"]["all_mean"], 0.4)
        with self.assertRaises(ValueError):
            b.summarize(rows * 2)
        self.assertEqual(b.profile([[1, 0]] * 8, [[1, 0]] * 7 + [[2, 0]]), 7)

    def test_exclusions(self):
        batch = dict(
            schema=cards20.SCHEMA,
            split="test",
            author="new",
            consent=True,
            responses=[
                dict(id=r["id"], text="Synthetic test request") for r in cards20.cards("test")
            ],
        )
        train = dict(split="train", author="prior", text="different")
        self.assertEqual(len(w.validate([batch], [train])), 6)
        for change in [dict(author="NEW"), dict(text="synthetic   TEST request")]:
            with self.assertRaises(ValueError):
                w.validate([batch], [dict(train, **change)])
        self.assertIn("evaluation only.", w.kit())
        self.assertNotIn("training and evaluation.", w.kit())

    def test_registered_axes(self):
        from unittest.mock import patch
        import numpy as np
        from cadbench import observations23, organic16_mesh

        # A translated, unequal box must fill all three resampled front views.
        shape = cq.Workplane().box(18, 12, 6).translate((10, 7, -4)).val()
        _, arrays = organic16_mesh.targets(loft19_eval.triangles(shape))
        with patch.object(observations23.t, "features") as f:
            observations23.features(arrays)
            points, normals, views = f.call_args.args
            self.assertTrue(np.allclose(np.linalg.norm(normals, axis=1), 1))
            self.assertTrue(np.all((points >= -1e-6) & (points <= 1 + 1e-6)))
            self.assertTrue(all(np.allclose(v[3:-3, 3:-3], 1) for v in views))
        arrays["normals"] *= 0
        with self.assertRaises(ValueError):
            observations23.features(arrays)

    def test_adaptation(self):
        import torch
        from cadbench import adapt23, topology23 as t

        model = t.Model()
        x = torch.zeros(2, 2, 8, t.WIDTH)
        y = torch.ones(2, 8, dtype=torch.long)
        old = model.project.weight.detach().clone()
        adapt23.fit(model, (x + 1, y), (x, y), steps=1)
        self.assertFalse(torch.equal(old, model.project.weight))
        self.assertFalse(model.training)
        row = dict(asset_id="same", sha256="x", project_id="p", family_id="f", source="s")
        with self.assertRaisesRegex(ValueError, "overlap"):
            adapt23.training([(None, row)], [(row, "fp")], [])
