import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from cadbench import recover36 as rec, revise36, study36


class Recovery(unittest.TestCase):
    def setUp(self):
        self.row = study36.example("test", 0)
        self.data = self.row["observations"]

    def test_held_families_and_determinism(self):
        self.assertFalse(set(study36.FAMILIES["train"]) & set(study36.FAMILIES["test"]))
        self.assertEqual(self.row, study36.example("test", 0))
        with self.assertRaises(ValueError):
            study36.train([self.row], None, 36)

    def test_signed_placement_and_multi_driver_recovery(self):
        target = self.row["target"]
        pred, report = rec.recover(self.data)
        self.assertEqual(report["excluded_observations"], self.row["faults"])
        self.assertTrue(study36.matches(target, pred, [{}, *study36.changes(target)]))
        self.assertEqual(len(pred["relations"]["f0_x"]["terms"]), 3)
        self.assertIn("f0_tilt", pred["relations"])

    def test_failed_neural_choice_is_checked(self):
        model = rec.ranker()
        for p in model.parameters():
            torch.nn.init.zeros_(p)
        with self.assertRaises(rec.Review):
            rec.recover(self.data, model, fallback=False)
        pred, report = rec.recover(self.data, model)
        self.assertGreater(report["fallback_fields"], 0)
        self.assertEqual(report["excluded_observations"], self.row["faults"])

    def test_bad_evidence(self):
        for state in self.data["states"]:
            state["parameters"]["margin"] = 30
        with self.assertRaises(rec.Review):
            rec.recover(self.data)
        with self.assertRaises(rec.Review):
            rec.recover(dict(self.data, states=self.data["states"][:1]))

    def test_conflicting_observations(self):
        for i in (1, 2):
            self.data["states"][i]["fields"]["f0_x"] += 20 * i
        with self.assertRaises(rec.Review):
            rec.recover(self.data)

    def test_lock_and_immutable_undo(self):
        pred, _ = rec.recover(self.data)
        before = copy.deepcopy(pred)
        change = study36.changes(pred)[0]
        for lock in ("width", "@f0_x", "f0_x", "unknown"):
            with self.assertRaises(rec.Review):
                rec.edit(pred, change, [lock])
        with self.assertRaises(ValueError):
            rec.edit(pred, {"width": 5})
        self.assertEqual(pred, before)

    def test_branch_and_final_default(self):
        pred, _ = rec.recover(self.data)
        a, b, c = study36.changes(pred)
        job, h = revise36.plan(pred, dict(locked=["thickness"], steps=[a, b, "undo", c]))
        self.assertEqual(h["timeline"], [0, 1, 2, 1, 3])
        self.assertEqual(h["step_order"], [3, 0, 1, 2])
        self.assertEqual(job["parameters"], pred["parameters"] | a | c)
        self.assertEqual(len(job["edits"]), 3)
        with self.assertRaises(ValueError):
            revise36.plan(pred, dict(locked=[], steps=["undo"]))

    def test_failed_native_cannot_publish_current(self):
        pred, _ = rec.recover(self.data)
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(revise36.native34, "execute", return_value={"accepted": None}),
        ):
            root = Path(d) / "result"
            with self.assertRaises(RuntimeError):
                revise36.execute(pred, dict(locked=[], steps=[study36.changes(pred)[0]]), root)
            self.assertFalse((root / "current.json").exists())

    def test_ambiguous_leave_one_out(self):
        # Two different slopes fit if either of two informative probes is dropped.
        data = dict(
            groups=[],
            states=[
                dict(parameters={"width": 50 + x}, fields={"f0_x": y})
                for x, y in [(0, 0), (0, 0), (0, 0), (1, 1), (2, 4)]
            ],
        )
        with self.assertRaisesRegex(rec.Review, "Ambiguous"):
            rec.recover(data)

    def test_clean_recovery_and_empty_input(self):
        target = self.row["target"]
        data = rec.observe(target, [s["parameters"] for s in self.data["states"]])
        pred, report = rec.recover(data)
        self.assertFalse(report["excluded_observations"])
        self.assertTrue(study36.matches(target, pred, study36.changes(target)))
        with self.assertRaises(rec.Review):
            rec.recover(dict(groups=[], states=[]))

    def test_partition_replay_detects_label_changes(self):
        import json
        from cadbench.audit36 import partitions

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "test.jsonl"
            path.write_text(json.dumps(self.row) + "\n")
            self.assertEqual(partitions(root, {"test": 1}), 1)
            self.row["faults"] = {}
            path.write_text(json.dumps(self.row) + "\n")
            with self.assertRaises(ValueError):
                partitions(root, {"test": 1})

    def test_curved_measurements_are_advisory(self):
        import math
        import cadquery as cq
        from cadbench.measure36 import measure

        sphere = cq.Workplane("XY").sphere(5).val()
        result = measure(sphere)
        self.assertTrue(result["review_required"])
        self.assertAlmostEqual(result["adaptive"][-1]["volume"], 500 * math.pi / 3, places=5)
        self.assertLess(abs(result["triangulated"]["area"] / (100 * math.pi) - 1), 0.01)
        with self.assertRaises(ValueError):
            measure(cq.Compound.makeCompound([sphere, sphere.translate((20, 0, 0))]))
