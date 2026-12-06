import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cadbench import multi29 as m, multi29_train as train, organic28


class Editor(unittest.TestCase):
    def test_program(self):
        self.assertEqual([m.target(a, 3, 1) for a in range(5)], [3, 0, 2, 0, 4])
        self.assertEqual(m.target(2, 3, 3), m.ASK)
        self.assertEqual(m.target(3, 2, 0), m.ASK)
        r = dict(channels=3, through=1)
        self.assertEqual(m.decision([2, 2, 3, 1], r)["status"], "proposal")
        for row in ([2, 3, 3, 1], [2, 2, 2, 1], [4, 2, 3, 1], [2, 4, 3, 1], [1, 1, 3, 1]):
            self.assertEqual(m.decision(row, r)["status"], "ask")
        self.assertEqual(m.predict(None, {}, "do not open any channels", r)["status"], "ask")
        self.assertFalse(set(m.SHIFT) & {s for g in m.TRAIN for s in g})
        self.assertTrue(all(1 not in m.tokens(s) for s in m.SHIFT))
        with self.assertRaises(ValueError):
            m.tokens("open " * 13)

    def test_observations_and_models(self):
        _, a = organic28.sample(organic28.design(2))
        x = m.features(a)
        self.assertEqual(x.shape, (5, 8))
        self.assertEqual(x[2:, 0].sum(), 3)
        a.pop("triangles_mm")
        np.testing.assert_array_equal(m.features(a), x)
        with self.assertRaises(ValueError):
            m.features(dict(a, normals=a["normals"][:1]))
        for size in m.SIZES:
            model = m.Editor(size).eval()
            t = torch.tensor([m.tokens("open all channels")])
            with torch.no_grad():
                scores = model(torch.tensor(x)[None], t)
            self.assertEqual([v.shape[1] for v in scores], [5, 5, 4, 4])
            self.assertTrue(all(torch.isfinite(v).all() for v in scores))

    def test_replay_and_edit(self):
        recipe = organic28.design(0)
        meta, arr = organic28.sample(recipe)
        record = dict(recipe=recipe, mesh=meta)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m.edit(None, record, arr, "unknown", root / "ask")
            self.assertEqual([p.name for p in (root / "ask").iterdir()], ["decision.json"])
            with self.assertRaisesRegex(ValueError, "observations"):
                m.edit(
                    None, record, dict(arr, points_mm=arr["points_mm"] + 1), "unknown", root / "bad"
                )
            with patch.object(m, "predict", return_value=m.decision([0, 1, 1, 0], recipe)):
                with patch("cadbench.multi29_step.export", side_effect=ValueError("invalid STEP")):
                    with self.assertRaisesRegex(ValueError, "invalid STEP"):
                        m.edit(None, record, arr, "open all channels", root / "invalid", True)
                    self.assertFalse((root / "invalid").exists())
                m.edit(None, record, arr, "open all channels", root / "ok")
            out = json.loads((root / "ok/record.json").read_text())
            self.assertEqual(out["recipe"], dict(recipe, through=1))
            self.assertGreater((root / "ok/part.stl").stat().st_size, 84)
            with np.load(root / "ok/observations.npz") as again:
                m.edit(None, out, again, "unknown", root / "again")

    def test_scoring_counts_wrong_proposals_and_abstentions(self):
        rows = [(np.zeros((5, 8), np.float32), dict(organic28.design(2), through=1))]
        data = train.examples(rows, tuple((s,) for s in m.SHIFT))
        truth = data[2].numpy().copy()
        truth[0] = [1, 0, 3, 1]
        truth[1] = [4, 4, 3, 1]
        result = train.score(data, truth, set())
        self.assertEqual(
            [
                result[k]
                for k in ("wrong_edits", "missed_edits", "correct_edits", "correct_questions")
            ],
            [1, 1, 2, 1],
        )
        self.assertEqual(train.control(data, True).shape, (5, 4))

    def test_smooth_step_round_trip_with_blind_and_through_channels(self):
        from cadbench import multi29_step

        recipe = organic28.design(5)
        meta, _ = organic28.sample(recipe)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edited.step"
            report = multi29_step.export(recipe, meta, path)
            self.assertEqual(report["through"], 1)
            self.assertLess(report["relative_volume_error"], 0.05)
            self.assertTrue(path.is_file())
            with self.assertRaises(ValueError):
                multi29_step.export(recipe, meta, path)
