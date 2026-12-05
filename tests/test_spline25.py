import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import spline25 as s, spline25_train as train


def circle(r):
    a = np.arange(20) * np.pi / 10
    return (r * np.column_stack([np.cos(a), np.sin(a)])).tolist()


def recipe():
    return dict(
        schema=s.SCHEMA,
        levels_mm=[0, 4],
        layers=[[dict(outer=circle(10), holes=[circle(4)])]],
        expected_genus=1,
    )


class Splines(unittest.TestCase):
    def test_periodic_equivariance(self):
        model = s.Model().eval()
        x = torch.randn(2, 20, 12)
        torch.testing.assert_close(model(x.roll(3, 1)), model(x).roll(3, 1))
        self.assertTrue((model(x).abs() <= 0.55).all())

    def test_training_kernel_matches_cad(self):
        p = np.asarray(circle(10))
        curve = s.wire(p, 0).Edges()[0]._geomAdaptor().Curve().Curve()
        expected = (np.roll(p, 1, 0) + 4 * p + np.roll(p, -1, 0)) / 6
        actual = np.array([curve.Value(float(i)).Coord()[:2] for i in range(len(p))])
        np.testing.assert_allclose(actual, np.roll(expected, -1, axis=0), atol=1e-6)
        q = torch.tensor(p)[None]
        err = train.error(
            q, torch.ones_like(q), torch.tensor(expected - p)[None], torch.zeros(1, len(p))
        )
        self.assertLess(float(err.max()), 1e-8)

    def test_roundtrip_and_genus(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "valid"
            r = recipe()
            mesh, g = s.export(r, out)
            wrong = recipe()
            wrong["layers"][0][0]["holes"] = []
            with self.assertRaisesRegex(ValueError, "section topology"):
                s.verify_sections(mesh, wrong)
            self.assertEqual(g, 1)
            self.assertEqual(r, json.loads((out / "recipe.json").read_text()))
            r["expected_genus"] = 0
            failed = Path(tmp) / "rejected"
            with self.assertRaises(ValueError):
                s.export(r, failed)
            self.assertFalse(failed.exists())

    def test_spline_area(self):
        p = np.asarray(circle(10))
        exact = s.area(p)
        self.assertAlmostEqual(s.area(p + [100, 25]), exact)
        self.assertAlmostEqual(s.area(p[::-1]), -exact)
        self.assertLess(exact, np.pi * 100)
        face = s.cq.Face.makeFromWires(s.wire(p, 0))
        self.assertAlmostEqual(face.Area(), exact, delta=1e-4)

    def test_invalid_observations(self):
        r = dict(recipe(), schema=s.cad.SCHEMA)
        with self.assertRaises(ValueError):
            s.features(dict(points_mm=np.ones((20, 3)), normals=np.zeros((20, 3))), r)

    def test_prediction_uses_measurements(self):
        r = dict(recipe(), schema=s.cad.SCHEMA)
        p = np.column_stack([circle(10), np.full(20, 2)])
        n = np.column_stack([circle(1), np.zeros(20)])
        torch.manual_seed(1)
        model = s.Model().eval()
        a = s.predict(model, dict(points_mm=p, normals=n), r)
        b = s.predict(model, dict(points_mm=p + [0.1, 0, 0], normals=n), r)
        self.assertNotEqual(a["layers"], b["layers"])
        self.assertEqual(r["layers"], recipe()["layers"])
