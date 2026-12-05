import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq
import numpy as np

from cadbench import benchmark26, generate26 as g


class Adaptive(unittest.TestCase):
    def test_exact_transition_and_constant_ties(self):
        p = np.ones((32, 16, 16))
        p[7:, :8] = 0
        p[23:, :, 8:] = 0
        self.assertEqual(g.partition(p), [0, 7, 23, 32])
        self.assertEqual(g.partition(np.ones_like(p)), [0, 32])
        self.assertEqual(len(g.partition(p, 2)), 3)
        p[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            g.partition(p)

    def test_disconnected_refusal(self):
        p = np.zeros((32, 16, 16))
        p[:, 1:5, 1:5] = p[:, 10:14, 10:14] = 1
        with self.assertRaises(ValueError):
            g.bands(p, 8)

    def test_world_coordinates_and_axis_order(self):
        c = np.array([5.0, -3.0, 9.0])
        span = np.array([8.0, 16.0, 4.0])
        shape = cq.Workplane().box(4, 8, 2).translate(tuple(c + [-2, 4, -1])).val()
        mesh = g.scan.triangles(shape)
        truth = np.zeros((32,) * 3)
        truth[:16, :16, 16:] = 1
        self.assertEqual(g.agreement(truth, mesh, c, span), 1)
        self.assertEqual(g.agreement(truth.transpose(0, 2, 1), mesh, c, span), 0)

    def test_editable_transition_and_through_opening(self):
        p = np.zeros((32, 32, 32))
        p[:, 4:28, 4:28] = 1
        p[11:, 24:, :] = 0
        p[:, 12:18, 12:18] = 0
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "part"
            _, genus, info = g.adaptive(p, np.zeros(3), np.ones(3) * 32, folder, 8)
            self.assertEqual(info["cuts"], [0, 11, 32])
            self.assertEqual(genus, 1)
            self.assertTrue((folder / "recipe.json").is_file())

    def test_refusal_and_invalid_loft_fallback(self):
        p = np.ones((32,) * 3)
        frame = (None, None, None, np.zeros(3), np.ones(3))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(g.observations23, "frame", return_value=frame),
            patch.object(g.field26, "predict", return_value=p),
            patch.object(g.adaptive25, "predict_registered", return_value=[]),
            patch.object(g.generate25, "generate", side_effect=lambda *args: ({}, {})),
            patch.object(g.loft26, "generate", return_value=(None, 1)),
        ):
            dest = Path(tmp) / "ok"
            report, _ = g.generate({}, None, None, None, dest)
            self.assertEqual(report["candidate"], "adaptive")
            self.assertFalse((dest / "loft").exists())
            p[:] = 0
            report, _ = g.generate({}, None, None, None, Path(tmp) / "empty")
            self.assertEqual(report["action"], "ask")

    def test_failed_cases_count_as_zero(self):
        score = dict(iou=0.8, same_genus=True)
        rows = [
            dict(choice=None, scores={}),
            dict(choice="loft", scores=dict(selected=score, loft=score)),
        ]
        result = benchmark26.summarize(rows)
        self.assertEqual(result["methods"]["selected"]["mean_all"], 0.4)
        self.assertIsNone(result["paired_delta"])


class Isolation(unittest.TestCase):
    def test_timeout_discards_partial_output(self):
        import subprocess
        from cadbench import isolated26

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("worker", 1)),
        ):
            dest = Path(tmp) / "result"
            with self.assertRaisesRegex(ValueError, "exceeded"):
                isolated26.generate({}, dest, 0, 1)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_isolated_replay(self):
        from cadbench import isolated26

        layer = [dict(outer=[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]], holes=[])]
        recipe = dict(schema=g.cad.SCHEMA, layers=[layer, layer], levels_mm=[0.0, 2.0, 4.0])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "result"
            mesh, genus = isolated26.generate(recipe, dest, 0, 120)
            self.assertEqual(genus, 0)
            self.assertGreater(len(mesh), 0)
            self.assertTrue((dest / "part.step").exists())
