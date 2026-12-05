"""Small synthetic fixtures for the paired geometry and intervention benchmark."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

from cadbench import bench15 as b, wording7


class Benchmark(unittest.TestCase):
    def setUp(self):
        self.q = wording7.reference([("hole", -23, -3, 7), ("rectangle", 17, "f1_y", 15, 6)])
        self.literal = wording7.reference([("rectangle", 17, -3, 15, 6), ("hole", -23, -3, 7)])
        self.linked = wording7.reference([("rectangle", 17, "f2_y", 15, 6), ("hole", -23, -3, 7)])
        self.edits = [{"f1_y": 8}, {"f2_length": 17}]

    def test_reorder_freezes_nominal_mapping_and_checks_live_edit(self):
        for candidate, n in [(self.linked, 2), (self.literal, 1)]:
            result = b.score(self.q, self.edits, dict(request=candidate))
            self.assertTrue(result["starting_shape"])
            self.assertEqual(result["matched_edits"], n)
            self.assertEqual(result["matched_links"], n - 1)
            self.assertEqual(result["edits"][0]["applied"], {"f2_y": 8})
            self.assertEqual(result["ready_all_trials"], n == 2)

    def test_shape_takes_priority_over_dimensions(self):
        candidate = deepcopy(self.linked)
        candidate["features"][0]["kind"] = "slot_x"
        result = b.score(self.q, self.edits, dict(request=candidate))
        self.assertFalse(result["starting_shape"])
        self.assertFalse(result["all_trials"])

    def test_reversed_link_cannot_edit_derived_handle(self):
        candidate = wording7.reference([("rectangle", 17, -3, 15, 6), ("hole", -23, "f1_y", 7)])
        result = b.score(self.q, self.edits, dict(request=candidate))
        self.assertTrue(result["starting_shape"])
        self.assertFalse(result["all_trials"])
        self.assertEqual(result["edits"][0]["status"], "failed")
        self.assertEqual(result["matched_links"], 0)

    def test_preview_is_distinct_from_resolved_and_abstention(self):
        a = dict(request=self.linked, pending=[{"key": "size"}])
        r = b.score(self.q, self.edits, a)
        self.assertTrue(r["all_trials"])
        self.assertFalse(r["ready_shape"])
        self.assertFalse(r["ready_all_trials"])
        empty = b.score(self.q, self.edits, dict(abstention="No proposal"))
        t = b.summarize([r, empty])
        self.assertEqual((t["pending"], t["abstentions"], t["edit_trials"]), (1, 1, 4))

    def test_simulation_only_answers_offered_choices_after_prediction(self):
        calls = []
        choices = [dict(key="f1_y", options=["independent", "f2_y"], required=True)]

        def inspect(prompt):
            calls.append(prompt)
            return dict(request=self.literal, trace=dict(choices=choices, answers={}))

        def answer(proposal, answers):
            calls.append(answers)
            return dict(request=self.linked, trace=dict(choices=choices, answers=answers))

        cases = [
            dict(text=s, mode=s, layout="fixture", request=self.q, edits=self.edits)
            for s in ("alpha", "beta")
        ]
        report = b.evaluate(cases, {"gen15": SimpleNamespace(inspect=inspect)}, answer)
        self.assertEqual(calls, ["alpha", "beta", {"f1_y": "f2_y"}, {"f1_y": "f2_y"}])
        self.assertEqual(report["summary"]["gen15"]["all_trials"], 0)
        self.assertEqual(report["summary"]["reference_assisted"]["ready_all_trials"], 2)
        choices[0]["options"] = ["independent"]
        self.assertEqual(b.replies(self.q, inspect("gamma")), {})

    def test_invalid_or_empty_edit_suite_rejected(self):
        self.assertEqual(len(b.trials(self.q)), len(self.q["parameters"]))
        for bad in ([], [{"f2_y": 10}], [{"f1_y": -3}], self.edits * 2):
            with self.assertRaises(ValueError):
                b.trials(self.q, bad)


if __name__ == "__main__":
    unittest.main()
