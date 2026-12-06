import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadbench import organic37 as cage, organic37_benchmark, organic37_capture, organic37_field


def torus():
    a, b = np.indices((24, 12))
    u, v = 2 * np.pi * a / 24, 2 * np.pi * b / 12
    r = 10 + 3 * np.cos(v)
    p = np.stack([r * np.cos(u), r * np.sin(u), 3 * np.sin(v)], axis=-1)
    q = np.roll(p, -1, 0)
    s = np.roll(p, -1, 1)
    t = np.roll(q, -1, 1)
    return np.stack([p, q, t, p, t, s], axis=2).reshape(-1, 3, 3)


class Organic37Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = cage.infer(torus(), 256)

    def test_tunnel_edit_and_step(self):
        self.assertEqual(self.recipe["tunnels"], 1)
        self.assertLessEqual(len(self.recipe["faces"]), 256)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shape.step"
            edited = cage.edit(self.recipe, height=1.1, twist_deg=8, waist=1.03, taper=0.95)
            shape = cage.export(edited, path)
            self.assertTrue(shape.isValid())
            self.assertEqual(cage.edit(edited, **cage.DEFAULT), self.recipe)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                cage.export(edited, path)

    def test_invalid(self):
        for kwargs in [
            dict(waist=True),
            dict(height=float("nan")),
            dict(twist_deg=91),
            dict(typo=1),
        ]:
            with self.assertRaises(ValueError):
                cage.edit(self.recipe, **kwargs)
        with self.assertRaises(ValueError):
            cage.infer(torus()[1:])
        with self.assertRaises(ValueError):
            cage.geometry(dict(self.recipe, tunnels=0))
        bad = copy.deepcopy(self.recipe)
        bad["faces"][0][0] = -1
        with self.assertRaises(ValueError):
            cage.geometry(bad)

    def test_field_registration(self):
        p = np.zeros((64,) * 3)
        p[8:24, 16:48, 32:64] = 1
        tri = organic37_field.contour(p, [1, 2, 3], [64, 32, 16])
        np.testing.assert_allclose(tri.min((0, 1)), [-15, 2, -3], atol=0.01)
        np.testing.assert_allclose(tri.max((0, 1)), [17, 18, 1], atol=0.01)
        with self.assertRaises(ValueError):
            organic37_field.contour(p * np.nan, [0] * 3, [1] * 3)
        with self.assertRaises(ValueError):
            organic37_capture.fit(np.zeros((32,) * 3), [0] * 3, [1] * 3)

    def test_advisory_archive(self):
        p = np.zeros((32,) * 3)
        p[12:20, 12:20, 12:20] = 1
        data = dict(
            probability_zxy=p,
            center_mm=[1, 2, 3],
            span_mm=[40, 50, 60],
            available_xyz=[True, False, False],
            weights_sha256="0" * 64,
            advisory_only=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "field.npz"
            dest = Path(tmp) / "build"
            for invalid in [
                dict(span_mm=[40, -1, 60]),
                dict(available_xyz=[0, 1, 0]),
                dict(advisory_only=False),
            ]:
                np.savez(src, **(data | invalid))
                with self.assertRaises(ValueError):
                    organic37_capture.convert(src, dest, 128)
                self.assertFalse(dest.exists())
            np.savez(src, **data)
            result = organic37_capture.convert(src, dest, 128)
            self.assertTrue(result["review_required"])
            self.assertEqual(result["predicted_tunnels"], 0)
            self.assertTrue((dest / "part.step").exists())
            with self.assertRaises(ValueError):
                organic37_capture.convert(src, dest, 128)

    def test_abstentions(self):
        no = dict(prior=None, cage=None, selected=None, recommend=False)
        rows = [dict(project="a", sparse=no, mesh=no)]
        result = organic37_benchmark.summarize(rows)
        self.assertIsNone(result["mesh"]["selected"]["iou"])
        self.assertEqual(result["sparse"]["selected"]["mean_all"], 0)
        with self.assertRaises(ValueError):
            organic37_benchmark.summarize(rows * 2)
