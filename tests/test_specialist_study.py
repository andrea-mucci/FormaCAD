import unittest
from unittest.mock import patch

from formacad.solvers import specialist_edits as edits
from scripts import numeric_gates, select_specialist, specialist_panel, specialist_study


class PolicyTest(unittest.TestCase):
    def test_numeric_gates_are_independent_paired_and_keep_failures(self):
        rows = [
            dict(
                steps={
                    "stock_yaw": dict(fixed=1, broke=0, before=0, after=1),
                    "through_outline": dict(fixed=0, broke=1, before=1, after=0),
                }
            )
            for _ in range(5)
        ]
        rows.append(dict(failure="interrupted", steps={}))
        pooled = numeric_gates.aggregate(rows)
        self.assertEqual(pooled["enabled"], ["stock_yaw"])
        self.assertEqual(pooled["n"], 6)
        self.assertEqual(pooled["failures"], 1)
        self.assertEqual(pooled["steps"]["stock_yaw"]["p"], 1 / 32)
        self.assertEqual(pooled["steps"]["through_outline"]["before"], 5)

    def test_field_direction_at_one_mm(self):
        before = {("through.x", 1): (0, 1.1, 1, 2), ("through.y", 1): (0, 1, 1, 3)}
        after = {("through.x", 1): (0, 1, 1, 2), ("through.y", 1): (0, 1.1, 1, 3)}
        delta = numeric_gates.changes(numeric_gates.FIELDS["through_outline"], before, after)
        self.assertEqual(delta, dict(n=2, fixed=1, broke=1))

    def test_specialist_precedes_overlapping_count_and_sibling(self):
        rows = [
            dict(index=1, action="count", gain=0.3),
            dict(index=3, action="remove", gain=0.6),
            dict(index=1, action="change", confidence=0.7, gain=0.0),
            dict(index=1, action="step_sibling", gain=0.9),
        ]
        opts = dict(extra=edits.EXTRA, change=0.5, none=None)
        self.assertEqual(edits.choose(rows, opts), (1, 2))
        opts["change"] = 0.7
        self.assertEqual(edits.choose(rows, opts), (1, 3))

    def test_other_is_mandatory_even_after_repair_or_change(self):
        signals = edits.signals({1: {"other": 0.6, "through": 0.4}}, None, False, False, [], [], 1)
        self.assertTrue(signals["mandatory"])
        self.assertEqual(signals["other"], 0.6)
        self.assertEqual(signals["confidence"], 0.6)

    def test_gate_compares_each_edit_against_enabled_predecessors(self):
        rows = list(range(1000))

        def answer(i, option):
            change = option["change"] == 0.7 and i < 10
            count = "count" in option["extra"] and 10 <= i < 15
            remove = "remove" in option["extra"] and 15 <= i < 19
            return dict(exact=int(change or count or remove))

        with patch.object(specialist_study, "option", answer):
            [(result, history)] = select_specialist.candidates(rows)
        self.assertEqual(result, dict(change=0.7, none=None, extra=["count"]))
        self.assertEqual(history[-1]["trials"][0]["gain"], 4)

    def test_rule_10_uses_best_p2_and_complete(self):
        p2 = [dict(complete=x, n=1000) for x in (480, 500, 520)]
        self.assertFalse(select_specialist.rule10(p2, dict(n=1000, complete=534))["passed"])
        self.assertTrue(select_specialist.rule10(p2, dict(n=1000, complete=535))["passed"])
        with self.assertRaises(ValueError):
            select_specialist.rule10(p2[:2], dict(n=1000, complete=540))

    def test_capture_counts_and_held_domains(self):
        panel = specialist_panel
        self.assertEqual(
            {k: len(list(panel.plan(k))) for k in panel.GROUPS},
            dict(dev=1000, devscope=1128, diagnosis=300, test=3448, train=1000, shift=1800),
        )
        self.assertEqual(panel.START["near"], 110700000)
        self.assertEqual(panel.START["dev_near"], 113600000)
        self.assertEqual({panel.START[k] for k in panel.SHIFT}, {115000000})
        self.assertEqual(len(set(panel.START[k] for k in (*panel.SCOPE, *panel.DEV_SCOPE))), 12)

    def test_failure_retains_all_variants_and_all_truth_openings(self):
        actions = list(edits.variants())
        result = specialist_study.failed("interrupted", actions)
        self.assertEqual(len(result["index"]), 160)
        self.assertTrue(all(not specialist_study.option(result, x)["complete"] for x in actions))
        self.assertEqual(
            specialist_study.by_family([["through", "top", 0, 0, 6]], None),
            {"through": dict(n=1, found=0, right=0)},
        )
