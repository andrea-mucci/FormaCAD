import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cadbench import inspect41 as inspect, profile41 as profile, shared41 as shared, shared41_eval


class DrawingTests(unittest.TestCase):
    def test_checked_edit_retains_only_passing_step(self):
        from cadbench import checked41, dimensions40

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "record.json"
            src.write_text(json.dumps(dict(recipe=profile.organic28.design(1))))
            dimensions40.run(src, {"height": 50}, 0.01, root / "start")
            drawing = root / "limits.json"
            drawing.write_text(json.dumps(dict(box=dict(span_z=[49.99, 50.01]))))
            self.assertTrue(checked41.run(root / "start", 1, drawing, root / "ok")["retained"])
            self.assertTrue((root / "ok/proposal/part.step").exists())
            drawing.write_text(json.dumps(dict(box=dict(span_z=[51, 52]))))
            self.assertFalse(checked41.run(root / "start", 1, drawing, root / "failed")["retained"])
            self.assertFalse((root / "failed/proposal").exists())
            self.assertTrue((root / "failed/inspection.json").exists())

    def test_unique_assignment_and_limits(self):
        rows = [[0, 0, 0, 1, 1], [2, 0, 0, 1, 1]]
        a = inspect.match([dict(x=[0, 2]), dict(x=[0, 0])], rows)
        self.assertTrue(a["passed"])
        self.assertEqual(a["pairs"][0]["observed"], 1)
        self.assertFalse(inspect.match([dict(x=[0, 0])] * 2, rows)["passed"])
        self.assertFalse(inspect.match([], rows)["passed"])
        for bad in ([True, 1], [2, 1], [0, float("nan")]):
            with self.assertRaises(ValueError):
                inspect.match([dict(x=bad)], rows)

    def test_web_and_registered_limits(self):
        shape = inspect.cq.Workplane("XY").circle(10).circle(4).extrude(6).val()
        spec = dict(
            box=dict(span_z=[5.99, 6.01]),
            top=[dict(x=[-0.01, 0.01], width_x=[7.99, 8.01])],
            web=dict(minimum_mm=5.9, z_mm=[2, 4]),
        )
        a = inspect.evaluate(shape, spec)
        self.assertTrue(a["passed"])
        self.assertAlmostEqual(a["checks"]["web"]["minimum_mm"], 6, places=5)
        spec["web"]["minimum_mm"] = 6.1
        self.assertFalse(inspect.evaluate(shape, spec)["passed"])
        spec["web"]["z_mm"] = [0]
        with self.assertRaises(ValueError):
            inspect.evaluate(shape, spec)

    def test_replay_cli_and_micron_controls(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "1"
            draft = folder / "draft"
            draft.mkdir(parents=True)
            source = folder / "source.step"
            step = draft / "part.step"
            profile.multi29_step.build(profile.organic28.design(1)).exportStep(str(source))
            step.write_bytes(source.read_bytes())
            (draft / "review.json").write_text(
                json.dumps(dict(source=profile.digest(source), step=profile.digest(step)))
            )
            rows = [dict(index=1, recovered=True), dict(index=2, recovered=False)]
            (root / "summary.json").write_text(json.dumps(dict(rows=rows, tolerance_mm=0.01)))
            output = root / "results"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cadbench.inspect41_eval",
                    "--study",
                    str(root),
                    "--output",
                    str(output),
                ],
                check=True,
                capture_output=True,
            )
            scores = json.loads((output / "summary.json").read_text())["summary"]
            self.assertEqual(scores.pop("attempts"), 2)
            self.assertEqual(set(scores.values()), {1})

    def test_shifted_loops(self):
        t = np.arange(64) * np.pi / 32
        ring = np.column_stack((np.cos(t), np.sin(t)))
        self.assertLess(profile.compare_loops([ring], [np.roll(ring, 4, axis=0)]), 1e-10)
        self.assertGreater(profile.compare_loops([ring], [ring + 0.2]), 0.2)
        self.assertLess(
            profile.compare_loops([ring, ring * 0.5 + 0.0001], [ring + 0.0001, ring * 0.5]), 0.001
        )
        with self.assertRaises(ValueError):
            profile.compare_loops([], [ring])

    def test_step_to_editable_without_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step = root / "part.step"
            r = dict(profile.organic28.design(2), through=3)
            profile.multi29_step.build(r).exportStep(str(step))
            a = profile.run(step, root / "draft", 0.01)
            self.assertEqual(a["unobserved"], ["floor_fraction"])
            self.assertLess(max(a["section_errors_mm"]), 0.01)
            recipe = json.loads((root / "draft/record.json").read_text())["recipe"]
            self.assertEqual(recipe["lobes"], r["lobes"])
            self.assertAlmostEqual(recipe["twist"], r["twist"], places=3)
            with self.assertRaises(ValueError):
                profile.run(step, root / "draft", 0.01)


class TrainingTests(unittest.TestCase):
    def test_metric_matches_nominal_and_ignores_absent_floor(self):
        x = torch.full((2, 9), 0.5)
        y = x.clone()
        y[:, 3] += 0.1
        state = torch.tensor([1, 1])
        lobes = torch.zeros(2, dtype=torch.long)
        self.assertEqual(float(shared.metric(x, y, state, lobes)), 0)
        state[0] = 0
        y.requires_grad_()
        loss = shared.metric(y, x, state, lobes)
        loss.backward()
        self.assertGreater(loss.item(), 0)
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertEqual(y.grad[1, 3].item(), 0)
        self.assertGreater(y.grad[0, 3].item(), 0)

    def test_geometry_in_mm(self):
        r = profile.organic28.design(0)
        x = torch.tensor([shared.m.q.j.continuous(r)], dtype=torch.float64)
        a, b = shared.landmarks(x, torch.tensor([0]), torch.tensor([r["lobes"] - 3]))
        self.assertAlmostEqual(float(a[0, 0]), r["radius_mm"] * (1 + r["flute"]))
        self.assertAlmostEqual(float(b[0, 0]), r["height_mm"])
        self.assertAlmostEqual(float(b[0, 3]), r["height_mm"] * r["floor_fraction"])

    def test_paired_scores_require_complete_request_counts(self):
        n = len(shared.m.q.base.language(shared.m.q.TEST)[1])
        row = dict(
            correct=n,
            guarded_correct=n,
            iou48=0.8,
            channel_state_accuracy=1,
            radius_mae_mm=0.2,
            height_mae_mm=0.4,
        )
        arms = ("parent", *shared.ARMS)
        reports = [
            dict(
                private=True,
                seed=i,
                weights=dict(parent=str(i)),
                ids=[1],
                steps=3,
                dataset="same",
                indexes={},
                details={k: [row.copy()] for k in arms},
                sections={k: dict(iou=0.8, both_counts=1) for k in (*arms, "raw")},
            )
            for i in (1, 2)
        ]
        self.assertEqual(shared41_eval.compare(reports)["metrics"]["wrong"]["means"]["metric"], 0)
        reports[0]["details"]["metric"][0].pop("guarded_correct")
        with self.assertRaises(ValueError):
            shared41_eval.compare(reports)

    def test_reject_duplicate_studies(self):
        with self.assertRaises(ValueError):
            shared41_eval.compare([dict(seed=1)] * 2)
