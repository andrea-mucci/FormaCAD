import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import camera
from formacad.kernel import program
from formacad.kernel.deadline import bounded
from formacad.solvers import local_search as search, type_search


STOCK = ["box", 80, 70, 30]
MOVE = ["move", 0, 0, 0]
HOLE = ["point", "top", 0, 0, 16, 14]
TRUTH = [STOCK, HOLE, ["yaw", 2], MOVE]


class LocalComparison(unittest.TestCase):
    def test_only_held_differences_count_and_missing_penalty_is_symmetric(self):
        actual = np.zeros(6)
        seen = np.array([1, 1, 1, 1, 0, 1], bool)
        left = (np.array([100, 0, 6, 0, 0, 0]), np.ones(6, bool))
        right = (np.array([0, 0.05, 1, 0, 0, 0]), np.array([1, 1, 1, 0, 0, 1], bool))
        held = np.arange(6) > 0
        result = search.compare(actual, seen, left, right, held)
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["old"], 2)
        self.assertAlmostEqual(result["new"], 4 / 3)
        self.assertAlmostEqual(
            result["margin"], -search.compare(actual, seen, right, left, held)["margin"]
        )
        self.assertEqual(search.compare(actual, seen, left, left, held)["margin"], 0)

    def test_ties_and_disagreement_with_unchanged_ask(self):
        other = type_search.merged_start(TRUTH)
        record = dict(index=1, end=2, candidate=other, action="sibling", fair=dict(margin=0.3))
        for gain in (0.1, -0.2):
            result, questions, actions = search.decide(TRUTH, [dict(record, gain=gain)], 0.1, 0.2)
            self.assertEqual(result, TRUTH)
            self.assertTrue(questions)
            self.assertFalse(actions)
        result, questions, actions = search.decide(TRUTH, [dict(record, gain=0.3)], 0.1, 0.2)
        self.assertEqual(result, other)
        self.assertFalse(questions)
        self.assertTrue(actions)
        with self.assertRaises(ValueError):
            search.tune([dict(panel="test")])
        self.assertEqual(
            search.tune(
                [
                    dict(
                        panel="dev",
                        truth=other,
                        fit=dict(
                            continuous=TRUTH,
                            continuous_score={"worst": 1},
                            comparisons=[dict(record, gain=0.08)],
                        ),
                    )
                ]
            )["m1"],
            0.05,
        )

    def test_no_rim_additions_or_removals_and_both_sides_refit(self):
        code = [STOCK, ["chamfer", "top", 2], HOLE, ["linear", 2, 22, 0], MOVE]
        from types import SimpleNamespace

        base = SimpleNamespace(code=code, tilt=[0] * 3)
        with (
            patch.object(search, "refit", return_value=base) as refit,
            patch.object(search, "pair", side_effect=lambda *a: dict(action=a[-2])),
        ):
            self.assertEqual(
                [r["action"] for r in search.comparisons(None, base, rims=True)],
                ["rim", "sibling", "count", "count", "remove"],
            )
            calls = [c.args[1] for c in refit.call_args_list]
            self.assertEqual([c[1][0] for c in calls], ["chamfer", "fillet"] + ["chamfer"] * 5)
            self.assertEqual(calls[2], code)
            self.assertEqual(calls[3][2][1:], HOLE[1:])
            self.assertEqual(calls[3][2][0], "blind")

    def test_repair_separates_mechanical_failure_from_raw(self):
        def run():
            bad = [STOCK, ["slot", "top", 0, 0, 14, 15, 7], ["through", "top", 999, 0, 6], MOVE]
            return search.repair(bad)

        result, reason, repair = bounded(60, run)
        self.assertEqual(reason, "slot major axis must exceed width")
        self.assertEqual(repair, dict(clamped=True, removed=[1]))
        self.assertEqual(len(result), 3)

    def test_real_render_local_swap_and_add(self):
        def run():
            obs = camera.render(program.triangles(TRUTH), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            draft = type_search.merged_start(TRUTH)
            result, info = search._refine(draft, obs, 0.1, 0.2, False, False, True)
            scene = type_search.Scene(obs)
            blank = scene.render([STOCK, *TRUTH[2:]], [0] * 3)
            added = search.addition(scene, blank)
            return result, info, added

        result, info, added = bounded(120, run)
        self.assertEqual(result[1][0], "point")
        self.assertEqual(result[-2], TRUTH[-2])
        self.assertEqual(info["continuous"][1][0], "blind")
        self.assertTrue(added["gain"] > 0.1)
        self.assertEqual(added["candidate"][1][0], "point")

    def test_historical_gate_superseded_by_strict_ratio(self):
        from scripts.local_controls import tally
        from scripts.supplement_controls import combine

        rows = [dict(restored=1, spurious=1)] + [dict(restored=1)] * 4 + [{}] * 495
        self.assertFalse(tally("add", rows)["enable"])
        rows[-1] = dict(restored=1)
        self.assertTrue(tally("add", rows)["enable"])
        rows[-2] = dict(failed=1)
        historical = tally("add", rows)
        self.assertFalse(historical["enable"])
        result = combine("add", historical, dict(attempts=1), [{}])
        self.assertTrue(result["enable"])
        self.assertTrue(result["base_enable_superseded"])
        self.assertEqual(result["n"], 501)
        self.assertFalse(
            combine("add", historical, dict(attempts=1, spurious=1), [{"spurious": 1}])["enable"]
        )
        with self.assertRaises(ValueError):
            tally("add", rows[:499])

    def test_stale_controls_rejected(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts import local_controls as controls

        with TemporaryDirectory() as root:
            directory = Path(root) / "local-controls/rim"
            controls.seal(directory, "rim")
            (directory / "source.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "control code changed"):
                controls.verified(Path(root), "rim")

    def test_span_diagnostic_checks_intrinsic_field_and_correct_axis(self):
        from scripts.fit_outliers import span_record

        stats = {}
        for truth, raw in [
            (["polygon", 6, 40, 15], ["polygon", 6, 34, 15]),
            (["box", 34, 50, 15], ["box", 34, 49, 15]),
            (["revolve", 34, 15, 12, 4], ["revolve", 34, 16, 12, 4]),
        ]:
            span_record(stats, [truth], [raw], [34, 49, 15])
        self.assertEqual(stats["polygon"], dict(n=1, same=1, span_off=1))
        self.assertEqual(stats["box"], dict(n=1, same=1, span_off=0))
        self.assertEqual(stats["revolve"], dict(n=1, same=0, span_off=0))
