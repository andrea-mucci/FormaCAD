import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cadbench import benchmark29, generate29, organic16, repair29
from cadbench.organic16_mesh import targets


def ring():
    a, b = np.meshgrid(
        np.arange(64) * 2 * np.pi / 64, np.arange(24) * 2 * np.pi / 24, indexing="ij"
    )
    radius = 18 + 3 * np.cos(b)
    p = np.stack((radius * np.cos(a), radius * np.sin(a), 3 * np.sin(b)), axis=-1)
    u, v = np.roll(p, -1, 0), np.roll(p, -1, 1)
    uv = np.roll(u, -1, 1)
    tri = np.stack([p, u, uv, p, uv, v], axis=2).reshape(-1, 3, 3)
    return tri @ Rotation.from_rotvec([0.5, 0.2, -0.8]).as_matrix() + [9, -8, 3]


class Repair(unittest.TestCase):
    def test_oblique_ring_and_edit(self):
        obs = targets(ring())[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            organic16.write(root / "decision.json", dict(candidate=None, genus={}))
            result, _ = repair29.repair(obs, root, root / "out")
            self.assertEqual(result["candidate"], "fit-torus")
            recipe = json.loads((root / "out/recipe.json").read_text())
            self.assertAlmostEqual(recipe["major"], 18, delta=0.1)
            recipe["minor"] = 4
            generate29.rebuild(recipe, root / "edit.step")
            expected = 2 * np.pi**2 * recipe["major"] * 16
            self.assertAlmostEqual(
                repair29.reopen(root / "edit.step").Volume() / expected, 1, places=5
            )
            with self.assertRaises(FileExistsError):
                generate29.rebuild(recipe, root / "edit.step")

    def test_fragment_and_wrong_normals(self):
        tri = ring()
        p, n = repair29.sample(tri, 2048)
        span = np.ptp(p, axis=0)
        self.assertTrue(repair29.support(p, n, span, tri)["accepted"])
        for normals, mesh in [(-n, tri), (n, tri[:20]), (n, np.concatenate([tri, tri + 100]))]:
            self.assertFalse(repair29.support(p, normals, span, mesh)["accepted"])

    def test_bored_cylinder(self):
        rng = np.random.default_rng(29)
        a = rng.uniform(0, 2 * np.pi, 1024)
        n = np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
        p = n.copy()
        p[:512] *= 8
        p[512:768] *= 4
        n[512:768] *= -1
        p[:, 2] = rng.uniform(-2, 2, len(a))
        p[768:, :2] *= rng.uniform(4, 8, (256, 1))
        p[768:, 2] = np.where(a[768:] < np.pi, -2, 2)
        n[768:, :2] = 0
        n[768:, 2] = p[768:, 2] / 2
        r = next(r for r in repair29.fits(p, n) if r["kind"] == "cylinder")
        self.assertAlmostEqual(repair29.build(r).Volume(), np.pi * 4 * (64 - 16))
        with self.assertRaises(ValueError):
            repair29.build(dict(r, bore=9))

    def test_refuse_and_recover(self):
        bad = dict(accepted=False, error=0)
        good = dict(accepted=True, error=1, observed=1, supported=1, aligned=1)
        self.assertIsNone(repair29.select({"a": bad}, "a"))
        self.assertEqual(repair29.select({"a": bad, "b": good}, "a"), "b")
        self.assertEqual(repair29.select({"a": good, "b": dict(good, error=0.9)}, "a"), "a")

    def test_rejections_score_zero(self):
        score = dict(iou=0.9, sections=8, same_genus=True)
        rows = [
            dict(project="a", scores=dict(previous=score), repaired=False),
            dict(project="b", scores=dict(selected=score), repaired=True),
        ]
        result = benchmark29.summarize(rows)
        self.assertEqual(result["methods"]["selected"]["mean_all"], 0.45)
        self.assertEqual(result["methods"]["screen_only"]["mean_valid"], None)
        with self.assertRaises(ValueError):
            benchmark29.summarize(rows * 2)
