from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from cadbench import dialog11, model11_data, repair11, repair12, repair12_data, repair12_eval

OUT = Path(__file__).resolve().parents[1] / "results/gen12/repair.json"


def refusal(text="set pocket depth to 10 mm", q=None):
    state = dialog11.turn(dialog11.start(q or model11_data.target()), text)
    assert state["status"] == "refused"
    return state


class LearnedCorrections(unittest.TestCase):
    def test_explicit_selection_recheck_and_undo(self):
        state = refusal()
        original = deepcopy(state)
        report = repair12.suggest(state, 2, 0.5)
        self.assertEqual(state, original)
        self.assertEqual(report["method"], "learned")
        self.assertEqual(report["weights_sha256"], repair12.load()[2])
        changed = repair12.apply(state, json.loads(json.dumps(report)), 1)
        self.assertEqual(
            changed["request"]["parameters"]["f3_recess"], report["choices"][0]["value_mm"]
        )
        self.assertEqual(dialog11.turn(changed, "undo")["request"], state["request"])
        with self.assertRaisesRegex(ValueError, "conversation changed"):
            repair12.apply(changed, report, 1)
        with self.assertRaisesRegex(ValueError, "listed"):
            repair12.apply(state, report, True)
        report["choices"][0]["command"] = "set pocket depth to 1 mm"
        with self.assertRaisesRegex(ValueError, "Alternatives changed"):
            repair12.apply(state, report, 1)

    def test_prediction_can_miss_nearest_but_never_certifies_it(self):
        state = refusal()
        # Force a farther, feasible radius first. Both directions must be verified.
        with patch.object(repair12, "priority", return_value=[0, 0, 1, 1]):
            report = repair12.suggest(state, 1, 0.5)
        self.assertFalse(report["nearest_certified"])
        self.assertEqual([a["ok"] for a in report["attempts"]], [True, False])
        self.assertEqual([c["value_mm"] for c in report["choices"]], [9])
        self.assertEqual(repair11.suggest(state, 1, 0.5)["choices"][0]["value_mm"], 9.5)

    def test_fallback_ignores_false_predictions_and_preserves_ties(self):
        case = list(repair12_eval.development())[6]
        state = refusal(case["text"], case["request"])
        with patch.object(repair12, "priority", return_value=[0.0] * 24):
            report = repair12.suggest(state, 12, 1)
        self.assertEqual([c["value_mm"] for c in report["choices"]], [-11, 11])
        self.assertTrue(report["nearest_certified"])
        with patch.object(repair12, "priority", return_value=[1.0] * 20):
            blocked = repair12.suggest(state, 10, 1)
        self.assertEqual(blocked["choices"], [])
        self.assertEqual(len(blocked["attempts"]), 20)

    def test_saved_variant_controls_feasibility(self):
        case = list(repair12_eval.development())[5]
        state = refusal(case["text"], case["request"])
        report = repair12.suggest(state, case["tolerance"], case["step"])
        passing = [a for a in report["attempts"] if a["ok"]]
        self.assertTrue(passing)
        self.assertTrue(all(len(a["checked"]) == 2 and a["value_mm"] >= -64 for a in passing))
        self.assertEqual(repair12.margins(repair12.changed(case["request"], "f1_x", -68))[2], -3)

    def test_declines_ambiguity_and_invalid_grids(self):
        with self.assertRaises(ValueError):
            repair12.suggest(refusal("set window Y to 3 mm"), 2, 1)
        state = refusal()
        for tol, step in [(1, 2), (1, 0), (101, 1), ("NaN", 1)]:
            with self.assertRaises(ValueError):
                repair12.suggest(state, tol, step)

    def test_long_holdout_and_recorded_scores(self):
        data = json.loads(OUT.read_text())
        _, training, weights = repair12.load()
        self.assertEqual(data["weights_sha256"], weights)
        self.assertEqual(data["training"], training)
        self.assertEqual(training["labels"], sum(training["stages"].values()))
        self.assertEqual({len(c["request"]["features"]) for c in repair12_data.cases(True)}, {2, 3})
        cases = list(repair12_data.cases(False))
        self.assertEqual({len(c["request"]["features"]) for c in cases}, {4, 5, 6, 7})
        self.assertEqual([r["case"] for r in data["held_out"]["rows"]], cases)
        self.assertEqual(
            [r["case"] for r in data["diagonal"]["rows"]], list(repair12_data.diagonal())
        )
        for key in ("development", "held_out", "diagonal"):
            self.assertEqual(repair12_eval.summary(data[key]["rows"]), data[key]["totals"])
        first, _ = repair12_eval.review(cases[0], 0)
        self.assertEqual(first, data["held_out"]["rows"][0])
