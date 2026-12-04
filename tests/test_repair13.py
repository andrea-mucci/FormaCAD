from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cadbench import (
    draft13,
    dialog11,
    repair7,
    repair12,
    repair12_data,
    repair13,
    repair13_eval,
    wording7,
)


OUT = Path(__file__).resolve().parents[1] / "results/gen13/repair.json"


def pocket():
    q = wording7.reference([("pocket", 0, 0, 12, 3)])
    return dialog11.turn(dialog11.start(q), "set pocket depth to 10 mm")


class PairCorrections(unittest.TestCase):
    def test_lock_target_explicit_choice_replay_and_undo(self):
        state = pocket()
        before = deepcopy(state)
        report = repair13.suggest(state, "thickness", "0", "2", "0.25")
        self.assertEqual(state, before)
        self.assertTrue(report["nearest_certified"])
        self.assertEqual(
            [c["values_mm"] for c in report["choices"]], [{"thickness": 10.25, "f1_recess": 10}]
        )
        edited = repair13.apply(state, json.loads(json.dumps(report)), 1)
        self.assertEqual(edited["focus"], "f1_recess")
        self.assertEqual(edited["history"][-1]["changed_mm"], report["choices"][0]["values_mm"])
        self.assertEqual(len(edited["undo"]), 1)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "session.json"
            path.write_text(json.dumps(edited))
            self.assertEqual(dialog11.load(path), edited)
            edited["history"][-1]["text"] = "set pair thickness 11 f1_recess 10"
            path.write_text(json.dumps(edited))
            with self.assertRaisesRegex(ValueError, "differs from replay"):
                dialog11.load(path)
        restored = dialog11.turn(edited, "undo")
        for key in ("request", "undo", "focus"):
            self.assertEqual(restored[key], state[key])
        with self.assertRaisesRegex(ValueError, "conversation changed"):
            repair13.apply(restored, report, 1)
        for index in (True, 0, 2):
            with self.assertRaisesRegex(ValueError, "listed"):
                repair13.apply(state, report, index)
        report["choices"][0]["command"] = "set pair thickness 11 f1_recess 10"
        with self.assertRaisesRegex(ValueError, "Alternatives changed"):
            repair13.apply(state, report, 1)

    def test_invalid_joint_commands_are_atomic(self):
        state = pocket()
        for command in (
            "set pair thickness 5 f1_recess 6",
            "set pair thickness 12 thickness 13",
            "set pair thickness 15 unknown 3",
            "set pair thickness 12",
            "set pair thickness nan f1_recess 4",
        ):
            result = dialog11.turn(state, command)
            self.assertEqual(result["status"], "refused")
            self.assertEqual(result["history"][-1]["changed_mm"], {})
            for key in ("request", "undo", "focus", "pending"):
                self.assertEqual(result[key], state[key])
        q = wording7.reference([("hole", -20, 0, 8), ("hole", 20, 0, 8)])
        pending = dialog11.turn(dialog11.start(q), "set hole diameter to 9 mm")
        self.assertTrue(pending["pending"])
        blocked = dialog11.turn(pending, "set pair f1_diameter 9 f2_diameter 10")
        self.assertEqual(blocked["pending"], pending["pending"])
        self.assertEqual(blocked["request"], q)
        with self.assertRaises(ValueError):
            repair13.suggest(blocked, "thickness", 1, 1, 1)

    def test_ties_require_two_changes_and_compiler_screening(self):
        # Two 2 mm holes would coincide. A move of (2,1) clears diagonal
        # contact in all eight symmetries, despite overlapping bounding boxes.
        case = next(c for c in repair13_eval.cases() if c["family"] == "coincident")
        state = repair13_eval.refusal(case)
        report = repair13.suggest(state, "f1_y", 2, 2, 1)
        self.assertEqual(len(report["choices"]), 8)
        self.assertTrue(report["nearest_certified"])
        self.assertEqual(report["screened"], 12)
        self.assertEqual(len(report["attempts"]), 8)
        for choice in report["choices"]:
            self.assertEqual(choice["distance_mm"], 5**0.5)
        blocked = repair13.suggest(state, "f1_y", 1, 1, 1)
        self.assertEqual(blocked["choices"], [])
        self.assertEqual(blocked["screened"], blocked["grid_points"])
        self.assertFalse(blocked["inconclusive"])

    def test_linked_changes_and_saved_overrides(self):
        cases = list(repair13_eval.cases())
        linked = repair13_eval.refusal(next(c for c in cases if c["family"] == "linked diameters"))
        report = repair13.suggest(linked, "f2_x", 0, 2, 1)
        self.assertEqual(report["choices"][0]["changed_mm"]["f2_diameter"], [10, 34])
        saved = repair13_eval.refusal(next(c for c in cases if c["family"] == "saved thickness"))
        report = repair13.suggest(saved, "thickness", 0, 3, 1)
        self.assertEqual(report["choices"], [])
        self.assertTrue(any(k.startswith("edit 1") for k in report["rejections"]))
        report = repair13.suggest(saved, "thickness", 3, 1, 1)
        self.assertTrue(report["choices"])
        self.assertEqual(len(report["attempts"][-1]["checked"]), 2)
        with self.assertRaises(ValueError):
            repair13.suggest(linked, "f2_diameter", 1, 1, 1)

    def test_recent_pattern_pitch_requires_explicit_context(self):
        q = draft13.rebuild(
            "Plate 100 x 60 x 8 mm. Hole at (-20,0) diameter 8 repeat 2 along x pitch 25."
        )["request"]
        state = dialog11.turn(dialog11.start(q), "set parameter f1_pitch_x to 28 mm")
        self.assertEqual(state["focus"], "f1_pitch_x")
        for text in ("nudge it right 1 mm", "nudge the previous one right 1 mm"):
            declined = dialog11.turn(state, text)
            self.assertEqual(declined["status"], "refused")
            self.assertIn("set parameter NAME", declined["reply"])
            self.assertEqual(declined["request"], state["request"])
            state = dialog11.turn(declined, "set parameter f1_x to -24 mm")
            self.assertEqual(state["status"], "applied")

    def test_bad_grids(self):
        state = pocket()
        for args in ((0, 0, 1), (1, 1, 0), (-1, 1, 1), (1, "NaN", 1), (32, 32, 1), (1, 1, "1e-8")):
            with self.assertRaises(ValueError):
                repair13.suggest(state, "thickness", *args)
        with self.assertRaises(ValueError):
            repair13.suggest(state, "f1_recess", 1, 1, 1)

    def test_kernel_failure_cannot_certify_a_farther_answer(self):
        state = pocket()
        original = repair7.verify

        def verification(q):
            if q["parameters"]["thickness"] == 11:
                return dict(ok=False, stage="comparison", reason="inconclusive", checked=[])
            return original(q)

        with patch.object(repair7, "verify", side_effect=verification):
            report = repair13.suggest(state, "thickness", 0, 3, 1)
        self.assertTrue(report["inconclusive"])
        self.assertFalse(report["nearest_certified"])
        self.assertEqual([c["values_mm"]["thickness"] for c in report["choices"]], [12])

    def test_recorded_scores_and_exhaustive_reproduction(self):
        data = json.loads(OUT.read_text())
        self.assertEqual(data["learned_weights_sha256"], repair12.load()[2])
        for name, reference, cases in (
            ("paired", "exhaustive", repair13_eval.cases()),
            ("diagonal", "single", repair12_data.diagonal()),
        ):
            rows = data[name]["rows"]
            self.assertEqual([r["case"] for r in rows], list(cases))
            self.assertEqual(data[name]["totals"], repair13_eval.summary(rows, reference))
            self.assertTrue(all(r["pair"]["values"] == r[reference]["values"] for r in rows))
        totals = data["paired"]["totals"]
        self.assertGreater(totals["rescued"], 0)
        self.assertGreater(totals["tied"], 0)
        self.assertLess(totals["pair"]["found"], totals["n"])
        self.assertEqual(totals["pair"]["accepted_and_undone"], totals["pair"]["choices"])
        row = data["paired"]["rows"][0]
        self.assertEqual(repair13_eval.pair_review(row["case"]), row)
