from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cadbench import repair7 as repair
from cadbench.repair7_eval import cases


class Repair(unittest.TestCase):
    def setUp(self):
        self.examples = {
            family: (request, allowed, target)
            for family, i, request, allowed, target in cases()
            if i == 0
        }

    def test_linked_changes_logged_without_mutation(self):
        request, allowed, target = self.examples["linked_holes"]
        saved = deepcopy(request)
        report = repair.suggest(request, allowed)
        self.assertEqual(report["delta"], target)
        self.assertTrue(report["review_required"])
        self.assertEqual(
            report["changes"][0]["parameters"]["large"], dict(before=20, after=12, derived=True)
        )
        report["suggestion"]["features"].clear()
        self.assertEqual(request, saved)

    def test_two_free_drivers_and_locked_dimension(self):
        request, allowed, target = self.examples["seat_floor_and_mouth"]
        self.assertEqual(repair.suggest(request, allowed)["delta"], target)
        result = repair.suggest(request, {"mouth": allowed["mouth"]})
        self.assertEqual(result["status"], "unresolved")
        self.assertNotIn("suggestion", result)

    def test_attached_bore_edit_matters(self):
        request, allowed, target = self.examples["attached_edit"]
        report = repair.suggest(request, allowed)
        self.assertEqual(report["delta"], target)
        self.assertEqual(len(report["attempts"][-1]["checked"]), 2)
        nominal = repair.suggest(request | dict(edits=[]), allowed)
        self.assertEqual(nominal["status"], "valid")
        self.assertNotIn("suggestion", nominal)

    def test_comparison_vetoes_even_when_guards_pass(self):
        request, _, _ = self.examples["already_valid"]
        with patch.object(repair, "compare_shapes", return_value=dict(ok=False)):
            report = repair.suggest(request, dict(x=[11]))
        self.assertEqual(report["status"], "unresolved")
        self.assertEqual([a["stage"] for a in report["attempts"]], ["comparison"] * 2)

    def test_grid_order_limits_and_validation(self):
        p = dict(x=0, y=0)
        grid = repair.candidates(p, dict(y=[2], x=dict(min=0.1, max=0.3, step=0.1)))
        self.assertEqual(grid[:4], [{}, {"x": 0.1}, {"x": 0.2}, {"x": 0.3}])
        self.assertEqual(grid[-1], dict(x=0.3, y=2))
        for bad in [
            dict(x=[True]),
            dict(x=[float("nan")]),
            dict(z=[1]),
            dict(x=[]),
            dict(x=dict(min=0, max=10, step=0)),
            dict(x=list(range(20)), y=list(range(20))),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                repair.candidates(p, bad)
        r, _, _ = self.examples["linked_holes"]
        with self.assertRaises(ValueError):
            repair.suggest(r, dict(large=[7]))

    def test_stress_review_cli(self):
        request, _, _ = self.examples["already_valid"]
        proposal = dict(request=request, feedback=dict(tested=dict(x=30)))
        with self.assertRaises(ValueError):
            repair.suggest_stress(proposal | dict(clarification={"required": True}), {})
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "proposal.json"
            dst = Path(tmp) / "review"
            src.write_text(json.dumps(proposal))
            with (
                patch(
                    "sys.argv",
                    [
                        "repair7",
                        str(src),
                        "--stress",
                        "--allow",
                        '{"x":[22]}',
                        "--output",
                        str(dst),
                    ],
                ),
                patch("builtins.print"),
            ):
                repair.main()
            report = json.loads((dst / "report.json").read_text())
            self.assertTrue(report["hypothetical"])
            self.assertEqual(report["original"]["parameters"]["x"], 30)
            self.assertEqual(report["source_request"], request)
            self.assertEqual(
                json.loads((dst / "suggestion.json").read_text())["parameters"]["x"], 22
            )
            self.assertEqual(json.loads(src.read_text()), proposal)


if __name__ == "__main__":
    unittest.main()
