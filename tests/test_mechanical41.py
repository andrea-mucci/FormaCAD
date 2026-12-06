from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np

from cadbench import mechanical41 as m, mechanical41_step as step, mechanical41_study as study


class RecoveryTests(unittest.TestCase):
    def test_unordered_noise_and_unknown_parent(self):
        row = study.example("test", 3)
        data = deepcopy(row["measurements"])
        pred, review = m.recover(data)
        self.assertTrue(review["review_required"])
        self.assertEqual((review["attached"], review["mirrored"], review["groups"]), (2, 2, 5))
        self.assertLessEqual(review["maximum_error_mm"], data["tolerance_mm"])
        self.assertEqual(data, row["measurements"])
        for edit in row["edits"]:
            self.assertLess(m.discrepancy(m.walls(row["target"], edit), m.walls(pred, edit)), 1e-8)
        for s in data["states"]:
            s["walls"].reverse()
        self.assertEqual(pred, m.recover(data)[0])

    def test_abstentions_and_ols(self):
        row = study.example("test", 0)
        report = study.evaluate(row)
        self.assertEqual(
            set(report["blocked"]), {"missing", "ambiguous", "rank", "inconsistent", "out_of_range"}
        )
        self.assertEqual(report["held_out_mm"], [0] * 3)
        self.assertGreater(max(report["ols_mm"]), 0)
        self.assertGreater(min(report["frozen_mm"]), 0)

    def test_no_forced_parent_or_partial_reflection(self):
        row = study.example("test", 0)
        p = row["target"]["parameters"]
        walls = m.walls(row["target"], {})
        child = next(w for w in walls if not w["outside"] and w["high"] > p["thickness"])
        child["x"] = 0
        with self.assertRaisesRegex(ValueError, "parent"):
            m.groups(walls, p)
        # A mirrored outer pair with dissimilar child motion must stay separate.
        row = study.example("train", 0)
        p = row["target"]["parameters"]
        walls = m.walls(row["target"], {})
        child = next(w for w in walls if not w["outside"] and w["high"] > p["thickness"])
        first = m.groups(walls, p)
        child["x"] += 0.5
        second = m.groups(walls, p)
        groups, _ = m.collapse([first, second])
        self.assertEqual([g["mirror"] for g in groups if g["kind"] == "boss"], ["none", "none"])

    def test_no_snapping_when_grid_ambiguous_or_wrong(self):
        x = np.arange(6, dtype=float)[:, None]
        with self.assertRaisesRegex(ValueError, "sixteenth"):
            m.snap(x, x * 0.1, 0.0001)
        with self.assertRaisesRegex(ValueError, "sixteenth"):
            m.snap(x * 0.001, x * 0.001, 0.01)
        np.testing.assert_allclose(m.snap(x, x * 0.125 + 2, 0.001), x * 0.125 + 2)

    def test_invalid_wall_data(self):
        row = study.example("test", 2)
        data = row["measurements"]
        for field, value in (
            ("outside", 1),
            ("low", float("nan")),
            ("diameter", -2),
            ("parent", 0),
        ):
            bad = deepcopy(data)
            bad["states"][0]["walls"][0][field] = value
            with self.assertRaises(ValueError):
                m.recover(bad)
        with self.assertRaises(ValueError):
            m.recover(dict(data, tolerance_mm=True))

    def test_read_reopened_walls_and_registration(self):
        row = study.example("test", 0)
        target = row["target"]
        shape = m.geo.oracle(target, {})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.step"
            shape.exportStep(str(path))
            for solid in (shape, step.read(path)):
                state = step.state(solid, target["parameters"])
                self.assertLess(m.discrepancy(state["walls"], m.walls(target, {})), 1e-5)
            with self.assertRaisesRegex(ValueError, "registration"):
                step.state(shape.translate((1, 0, 0)), target["parameters"])

    def test_extra_planar_cut_cannot_hide_behind_matching_wall_table(self):
        # Every observation contains the same unreported rectangular cut.
        params = dict(width=80, depth=60, thickness=8)
        probes = [params] + [params | {k: params[k] + delta} for k in params for delta in (-1, 1)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, p in enumerate(probes):
                solid = (
                    cq.Workplane()
                    .box(p["width"], p["depth"], p["thickness"], centered=(True, True, False))
                    .faces(">Z")
                    .workplane()
                    .hole(5)
                    .faces(">Z")
                    .workplane()
                    .center(18, 0)
                    .rect(4, 4)
                    .cutThruAll()
                )
                path = Path(tmp) / f"{i}.step"
                solid.val().exportStep(str(path))
                paths.append(path)
            with self.assertRaisesRegex(ValueError, "unexplained"):
                step.fit(paths, probes, 0.00001, 2)

    def test_refuse_unsupported_surface(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            step.measure(cq.Workplane().sphere(5).val())

    def test_training_loader_checks_both_partitions(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            study.run(root, 2, 1, 0, 1)
            train, stats = study.verified(root)
            self.assertEqual([r["split"] for r in train], ["train", "train"])
            self.assertEqual(stats["designs"], 3)
            path = root / "test.jsonl"
            path.write_text(json.dumps(train[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "changed partition"):
                study.verified(root)
            summary = study.read(root / "summary.json")
            summary["test"]["sha256"] = study.tools34.digest(path)
            (root / "summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "wrong partition"):
                study.verified(root)
