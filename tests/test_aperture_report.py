"""Denominators and scope checks in the locked Gen-61 aggregate report."""

from collections import Counter
import unittest

from scripts import aperture_panel as panel, report_aperture as report


class ApertureReport(unittest.TestCase):
    def stats(self):
        s = report.accumulator()
        for stage in report.STAGES:
            for p in panel.SHIFT + panel.SCOPE + ("test", "held", "train"):
                s["stages"][stage, p].update(n=panel.SIZE[p], complete=250)
            for k in panel.programs.HOLDOUTS:
                s["stages"][stage, "held/" + k].update(n=64, complete=10)
        s["stages"]["raw", "train"]["exact"] = 650
        s["stages"]["raw", "test"].update(executable=1960, exact=1200)
        s["stages"]["final", "test"] = Counter(
            n=2000, complete=1080, returned=600, returned_complete=510, returned_v3=582
        )
        s["designs"]["4-6"].update(n=50, exact=25)
        s["designs"]["no cuts"].update(n=1950)
        s["openings"]["4-6"].update(n=100, final_right=72)
        s["first_pass"]["no cuts"].update(n=1950)
        s["first_pass"]["all"].update(n=50, exact=25)
        s["fits"] = 2000
        return s

    def test_decisions_exact_at_limits_and_undefined(self):
        s = self.stats()
        self.assertTrue(all(all(outcomes) for outcomes in report.decisions(s).values()))
        s["designs"]["4-6"]["exact"] -= 1
        self.assertEqual(report.decisions(s)["L4"], [False, True])
        s["stages"]["final", "test"]["returned_complete"] -= 1
        self.assertEqual(report.decisions(s)["L2"], [True, False, True])
        s["stages"]["final", "extra"]["wrong"] = 6
        self.assertEqual(report.decisions(s)["L3"], [False, True, True, True, True])
        s["stages"]["continuous", "ordinary"]["complete"] = 0
        self.assertEqual(report.decisions(s)["L5"], [False, False])
        s["stages"]["final", "mouth"]["n"] -= 1
        with self.assertRaises(ValueError):
            report.decisions(s)

    def test_class_catches_count_reference_failures_as_wrong_and_asks_as_held(self):
        s = report.accumulator()
        row = dict(
            panel="mouth",
            group="octagonal-pocket",
            raw={},
            continuous=dict(
                geometry_v3=0, decision="return", decision_before_scope="return", verified=True
            ),
            final=dict(decision="ask", decision_before_scope="return", verified=True),
        )
        report.accumulate(s, row)
        self.assertEqual(s["stages"]["continuous", "mouth"]["wrong"], 1)
        self.assertEqual(s["stages"]["final", "mouth/octagonal-pocket"]["caught"], 1)
        self.assertEqual(s["stages"]["final", "mouth"]["wrong"], 0)
        with self.assertRaises(ValueError):
            report.accumulate(
                s,
                dict(
                    row,
                    final=dict(decision="return", decision_before_scope="refuse", verified=False),
                ),
            )

    def test_interruption_and_inference_error_stay_in_scope_denominator(self):
        scores = self.stats()
        group = "novel/affected-class"
        row = dict(
            panel="novel",
            group="affected-class",
            raw={"executable": 0},
            continuous=dict(decision="refuse", decision_before_scope="refuse", verified=False),
            final=dict(decision="refuse", decision_before_scope="refuse", verified=False),
        )
        total = report.accumulator()
        report.accumulate(total, row, inference_failure="interrupted")
        report.accumulate(total, row, inference_failure="RuntimeError")
        # A CAD grade failure after a successful forward is separate.
        report.accumulate(total, dict(row, raw={"executable": 0, "failure": "RuntimeError"}))
        for key in ("novel", group):
            c = total["stages"]["raw", key]
            self.assertEqual((c["n"], c["interrupted"], c["other_failures"]), (3, 1, 1))
            self.assertEqual(total["stages"]["final", key]["returned"], 0)
        with self.assertRaisesRegex(ValueError, "failed inference"):
            report.accumulate(
                total, dict(row, raw={"executable": 1}), inference_failure="interrupted"
            )

        scores["stages"]["raw", "novel"].update(interrupted=2, other_failures=1)
        scores["stages"]["final", "novel"].update(wrong=5, returned=20)
        scores["stages"]["raw", group].update(n=24, interrupted=2, other_failures=1)
        scores["stages"]["final", group].update(n=24, returned=3, wrong=1)
        lines = "\n".join(report.inference_tables({"6002": scores}))
        self.assertIn(
            "| novel | 264 | 2/1 · 244 · 5/264 (1.89%) → 7/264 (2.65%) → 8/264 (3.03%) |", lines
        )
        self.assertIn(
            "| novel/affected-class | 24 | 2/1 · 21 · 1/24 (4.17%) → 3/24 (12.50%) → 4/24 (16.67%) |",
            lines,
        )
        self.assertTrue(all(report.decisions(scores)["L3"]))

    def test_designs_by_first_pass_found_fraction(self):
        s = report.accumulator()
        grade = dict(
            exact=1, complete=0, decision="ask", decision_before_scope="ask", verified=False
        )
        row = dict(
            panel="test",
            group="",
            raw={},
            continuous=grade,
            final=grade,
            type_changes={},
            small_flips={},
            small_seconds=0.0,
        )
        for n, found, cohort in ((0, 0, "no cuts"), (2, 0, "none"), (2, 1, "some"), (2, 2, "all")):
            openings = dict(
                smallest="4-6" if n else "no cuts",
                bins={"4-6": {"n": n, "first_found": found}} if n else {},
            )
            report.accumulate(s, dict(row, openings=openings))
            self.assertEqual(s["first_pass"][cohort], Counter(n=1, exact=1, complete=0))
        with self.assertRaisesRegex(ValueError, "opening counts"):
            report.accumulate(
                s,
                dict(
                    row,
                    openings={"smallest": "no cuts", "bins": {"4-6": {"n": 1, "first_found": 1}}},
                ),
            )

    def test_pilot_projection_includes_wall_time_at_ten_hour_boundary(self):
        first = dict(step=1, attempt=0, active_seconds=8, session_wall_seconds=20)
        last = dict(step=40, attempt=0, active_seconds=15, session_wall_seconds=20 + 39 * 0.96)
        pilot = dict(
            history=[first, last],
            timing=True,
            defects=True,
            arm="P2",
            seed=6001,
            programs=2560,
            examples=2560,
            earlier_presentations=2_400_000,
            peak_lr=0.000175,
            schedule="warmup-cosine-zero",
            batch_size=64,
            steps=40,
            seconds=15,
            peak_reserved_bytes=1000000000,
            cpu_rest=30,
        )
        timing = report.continuation_timing(pilot)
        self.assertAlmostEqual(timing["projected_wall_hours"], 10)
        self.assertFalse(timing["skip"])
        last["session_wall_seconds"] += 1
        self.assertTrue(report.continuation_timing(pilot)["skip"])
        last["attempt"] += 1
        with self.assertRaisesRegex(ValueError, "unexpected local continuation pilot"):
            report.continuation_timing(pilot)

    def test_tables_keep_all_size_bins_and_shift_conditions(self):
        lines = "\n".join(report.confirmation_tables({"6001": self.stats()}))
        for k in (*report.BINS, *panel.SHIFT):
            self.assertIn("| " + k + " |", lines)
        self.assertIn("0/0 (undefined)", report.ratio(0, 0))
        self.assertIn("1080/2000 (54.00%)", lines)
