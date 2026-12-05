import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import torch

from cadbench import adapt22, pipeline22 as pipe, transfer22 as ev, quality21, unified22


class Pipeline(unittest.TestCase):
    def test_fallback(self):
        with patch.object(
            pipe.unified22, "generate", side_effect=[ValueError("bad fit"), ({}, {})]
        ) as call:
            _, report = pipe.initial(None, {})
            self.assertTrue(report["raw_fallback"])
            self.assertFalse(call.call_args.kwargs["refine"])

    def test_rank_without_truth(self):
        good = [0.0] * len(quality21.FIELDS)
        bad = [1.0] * len(good)
        estimator = quality21.fit(
            [dict(project="a", features=good, iou=1), dict(project="b", features=bad, iou=0)]
        )
        rows = dict(unified=dict(features=good, iou=0), corrected=dict(features=bad, iou=1))
        self.assertEqual(pipe.decide(estimator, rows)["candidate"], "unified")
        self.assertEqual(pipe.decide(estimator, dict(corrected=rows["corrected"]))["action"], "ask")
        self.assertEqual(pipe.decide(estimator, {})["action"], "ask")

    def test_rejected_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "review"
            with (
                patch.object(pipe, "read", return_value={}),
                patch.object(pipe.unified22, "load"),
                patch.object(pipe.correct22, "load"),
                patch.object(pipe, "initial", side_effect=ValueError("invalid")),
                patch.object(pipe.quality, "digest_paths", return_value={}),
            ):
                decision, meshes = pipe.build(
                    {}, dict(quality=None, unified=None, correction=None), out, instruction="edit"
                )
            self.assertEqual(decision["edit"]["action"], "defer")
            self.assertFalse(meshes)
            self.assertEqual(decision["action"], "ask")
            self.assertTrue((out / "decision.json").exists())
            self.assertFalse((out / "recipe.json").exists())

    def test_denominators(self):
        a = dict(iou=0.8)
        b = dict(failure="rejected")
        rows = [
            dict(id=i, project=i, unified=s, corrected=s, ranked=s, decision=dict(action=act))
            for i, (s, act) in enumerate([(a, "propose"), (b, "ask")])
        ]
        scores = ev.summarize(rows)["scores"]
        self.assertEqual(scores["ranked"]["mean"], 0.4)
        self.assertEqual(scores["proposed"]["count"], 1)
        with self.assertRaises(ValueError):
            ev.join(rows, rows[::-1])

    def test_no_cross_split(self):
        row = dict.fromkeys(["asset_id", "sha256", "project_id", "family_id", "source"], "a")
        with self.assertRaises(ValueError):
            adapt22.separated([row], [dict(row, asset_id="b")])

    def test_modality_isolation_and_ties(self):
        model = unified22.Model().eval()
        x = torch.zeros(3, 2, 5, 54)
        self.assertEqual(adapt22.retrieval(model, x)["points_to_views"]["top1"], 0)
        a = adapt22.embedding(model, x, 0)
        x[:, 1] = 10
        torch.testing.assert_close(a, adapt22.embedding(model, x, 0))

    def test_edit_receives_selected_recipe(self):
        good = [0.0] * len(quality21.FIELDS)
        bad = [1.0] * len(good)
        estimator = quality21.fit(
            [dict(project="a", features=good, iou=1), dict(project="b", features=bad, iou=0)]
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "review"
            with (
                patch.object(pipe, "read", return_value=estimator),
                patch.object(pipe.unified22, "load"),
                patch.object(pipe.correct22, "load"),
                patch.object(pipe, "initial", return_value=({"v": 1}, {})),
                patch.object(pipe.correct22, "correct", return_value=({"v": 2}, {})),
                patch.object(pipe.quality, "inspect_candidate", return_value=None),
                patch.object(pipe.quality, "features", side_effect=[bad, good]),
                patch.object(pipe.quality, "digest_paths", return_value={}),
                patch.object(pipe.unified22, "execute", return_value={"action": "ask"}) as edit,
            ):
                result, _ = pipe.build(
                    {},
                    dict(quality=None, unified=None, correction=None),
                    out,
                    instruction="change it",
                )
            self.assertEqual(result["candidate"], "corrected")
            self.assertEqual(edit.call_args.kwargs["before"], {"v": 2})
            self.assertEqual(result["edit"]["action"], "ask")

    def test_rehearsal_changes_only_encoder(self):
        model = unified22.Model()
        before = {k: v.clone() for k, v in model.named_parameters()}
        real = torch.randn(3, 2, 5, 54)
        replay = (real, torch.ones(3, 2, dtype=torch.bool))
        fitted = adapt22.fit(model, real, replay, steps=1)
        changed = [k for k, v in fitted.named_parameters() if not torch.equal(before[k], v)]
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith("encoder.") for k in changed))

    def test_compact_replay_and_identity(self):
        from cadbench.fallback22 import replay

        good = [0.0] * len(quality21.FIELDS)
        bad = [1.0] * len(good)
        model = quality21.fit(
            [dict(project="a", features=good, iou=1), dict(project="b", features=bad, iou=0)]
        )
        model["checkpoints"] = {"small": "fixed"}
        old = dict(id="a", project="a", candidates=[dict(name="small", features=good, iou=0.2)])
        previous = dict(checkpoints=model["checkpoints"], rows=[old])
        new = dict(
            id="a",
            project="a",
            decision=dict(candidates=dict(unified=dict(features=bad))),
            baseline=dict(iou=0.2),
            unified=dict(iou=0.9),
            corrected=dict(failure="invalid"),
        )
        current = dict(rows=[new])
        result = replay(current, previous, model)
        self.assertEqual(result["choices"], {"compact": 1})
        self.assertEqual(result["scores"]["ranked"]["mean"], 0.2)
        old["id"] = "different"
        with self.assertRaises(ValueError):
            replay(current, previous, model)
