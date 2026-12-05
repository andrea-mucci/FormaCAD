from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np
import torch

from cadbench import adapt26 as a, field26, loft19_eval


class PrivateField(unittest.TestCase):
    def test_registered_axis_order_and_hole(self):
        part = cq.Workplane("XY").box(8, 10, 12).faces(">Z").workplane().center(2, -2).hole(2, 5)
        tri = loft19_eval.triangles(part.val())
        center = np.array([0.0, 0.0, 0.0])
        span = np.array([8.0, 10.0, 12.0])
        x, y, z = np.moveaxis((field26.grid() - 0.5) * span, -1, 0)
        expected = ((x - 2) ** 2 + (y + 2) ** 2 >= 1) | (z < 1)
        np.testing.assert_array_equal(a.reference(tri, center, span), expected.ravel())

    def test_private_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "bounded/index.jsonl"
            index.parent.mkdir()
            index.write_bytes(b"first")
            weights = root / "weights.pt"
            torch.save(
                dict(schema=field26.SCHEMA, private=True, protected_indexes=[a.digest(index)]),
                weights,
            )
            a.check_release(weights, root)
            index.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                a.check_release(weights, root)
            torch.save(dict(schema=field26.SCHEMA), weights)
            a.check_release(weights, root)
            torch.save(dict(schema="wrong"), weights)
            with self.assertRaises(ValueError):
                a.check_release(weights, root)

    def test_fit_preserves_shape_and_updates(self):
        rng = np.random.default_rng(1)
        rows = [(rng.normal(size=(128, field26.WIDTH)), np.zeros(128, bool))]
        model = field26.Model()
        before = model[0].weight.detach().clone()
        a.fit(model, a.tensors(rows), a.tensors(rows), steps=2)
        self.assertFalse(torch.equal(model[0].weight, before))
        self.assertFalse(model.training)
