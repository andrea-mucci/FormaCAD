import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import camera
from formacad.eval import opening_evidence, scan_frame
from formacad.kernel import program
from formacad.kernel.deadline import bounded
from formacad.solvers import opening_choice, program_fit, type_search


STOCK = ["box", 80, 66, 30]
MOVE = ["move", 0, 0, 0]


class OpeningTests(unittest.TestCase):
    def test_exact_paired_sign_gate_and_denominator(self):
        def stats(gain, loss, n):
            ties = [0] * (n - gain - loss)
            return opening_evidence.edit_gate(
                [0] * gain + [1] * loss + ties, [1] * gain + [0] * loss + ties
            )

        self.assertTrue(stats(31, 16, 1000)["passed"])
        self.assertLess(stats(31, 16, 1000)["p"], 0.05)
        self.assertFalse(stats(10, 5, 1000)["passed"])
        self.assertFalse(stats(5, 0, 1001)["passed"])
        self.assertTrue(stats(5, 0, 1000)["passed"])
        self.assertEqual(stats(0, 0, 1000)["p"], 1.0)

    def test_gate_requires_paired_learned_development_from_same_weights(self):
        rows = [
            dict(panel="dev", origin="learned", sha=str(i), weights="a", fit={"failure": "invalid"})
            for i in range(1000)
        ]
        result = opening_evidence.select_edits(rows)
        self.assertFalse(result["edits"])
        self.assertFalse(result["questions"])
        self.assertTrue(all(g["n"] == 1000 for g in result["gates"].values()))
        for change in ({"panel": "scope"}, {"origin": "supplied"}, {"weights": "b"}, {"sha": "1"}):
            with self.assertRaises(ValueError):
                opening_evidence.select_edits([rows[0] | change, *rows[1:]])

    def test_scored_failure_fallback_and_conditional_tiny_step(self):
        fallback = dict(exact=1, complete=1, mandatory=[], uncertain=[], verified=False)
        row = dict(fit={"failure": "timeout"}, failed_option=fallback)
        for edits in ([], ["cross_family"]):
            self.assertEqual(opening_evidence._option(row, edits), fallback)

        def run():
            code = [STOCK, ["counterbore", "top", 0, 0, 3, 0, 5, 2], MOVE]
            obs = camera.render(program.triangles(code), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            return opening_choice._refine(code, obs, (), False, None)[1]["replay"]["continuous"]

        option = bounded(90, run)
        self.assertNotIn("tiny_step", [q["kind"] for q in opening_choice.questions(option, [])])
        self.assertIn(
            "tiny_step", [q["kind"] for q in opening_choice.questions(option, ["tiny_step"])]
        )
        option["mandatory"].append({"kind": "cut removed"})
        self.assertIn("cut removed", [q["kind"] for q in opening_choice.questions(option, [])])

    def test_families_independent_and_questions_marginal(self):
        self.assertEqual(opening_choice.action("blind", "point"), "bottom_sibling")
        self.assertEqual(opening_choice.action("counterbore", "countersink"), "step_sibling")
        self.assertEqual(opening_choice.action("through", "blind"), "cross_family")
        base = dict(complete=1, verified=True, mandatory=[], uncertain=[])
        cases = [base, base | dict(complete=0, uncertain=[{"kind": "small_type"}])]
        self.assertTrue(opening_evidence._question_gate(cases, [], "small_type")["passed"])
        self.assertFalse(opening_evidence._question_gate(cases, [], "step_type")["passed"])

    def test_no_ties_missing_candidates_or_cycles_as_winners(self):
        names = ["a", "b", "c"]
        pairs = {("b", "a"): 0.6, ("c", "a"): 0.3}
        self.assertEqual(opening_choice.tournament(names, pairs), ("a", 0.3))
        self.assertEqual(opening_choice.tournament(names, {("b", "a"): 0.7}), (None, 0))
        self.assertEqual(
            opening_choice.tournament(names, {("b", "a"): 0.5, ("a", "c"): 0.5, ("c", "b"): 0.5}),
            (None, 0),
        )

    def test_numeric_ranking_and_edit_evidence_are_disjoint_from_fit(self):
        fit = program_fit._partition(128)
        rank, held = opening_choice.partitions(fit)
        np.testing.assert_array_equal(fit.astype(int) + rank + held, np.ones_like(fit))
        self.assertGreater(rank.sum(), 0)
        self.assertGreater(held.sum(), rank.sum())

    def test_candidate_fits_are_invariant_to_held_values(self):
        def run():
            code = [STOCK, ["blind", "top", 0, 0, 6, 9], MOVE]
            obs = camera.render(program.triangles(code), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            scene = type_search.Scene(obs)
            base = scene.render(code, [0] * 3)
            held = opening_choice.partitions(scene.fit)[1]
            render = scene.render
            attempts = []

            def record(trial, tilt):
                attempts.append(repr(trial))
                return render(trial, tilt)

            scene.render = record
            opening_choice.small(scene, base, 1, [code[1]], held)
            first = attempts.copy()
            attempts.clear()
            scene.depth[:, ~scene.fit] = 12345
            scene.seen[:, ~scene.fit] = False
            opening_choice.small(scene, base, 1, [code[1]], held)
            return first, attempts

        before, after = bounded(90, run)
        self.assertGreaterEqual(len(before), len(opening_choice.DRILLS))
        self.assertEqual(before, after)

    def test_observed_small_stepped_hole_and_independent_fit(self):
        def run():
            truth = [STOCK, ["countersink", "top", 0, 0, 4, 0, 8, 3], MOVE]
            code = [STOCK, ["point", "top", 0, 0, 6, 9], MOVE]
            obs = camera.render(program.triangles(truth), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            scene = type_search.Scene(obs)
            base = scene.render(code, [0] * 3)
            _, held = opening_choice.partitions(scene.fit)
            rec = opening_choice.small(scene, base, 1, [code[1]], held)
            return rec

        rec = bounded(60, run)
        self.assertEqual(rec["winner"], "countersink")
        self.assertEqual(len(rec["pairs"]), 10)
        self.assertEqual(set(rec["tested"]), set(opening_choice.DRILLS))
        self.assertFalse(rec["weak"])
        self.assertEqual(rec["action"], "cross_family")
        self.assertGreater(rec["seconds"], 0)

    def test_isolated_flip_uses_refitted_incumbent_even_when_diagnostic_differs(self):
        def run():
            truth = [STOCK, ["countersink", "top", 0, 0, 4, 0, 8, 3], MOVE]
            code = [STOCK, ["point", "top", 0, 0, 6, 9], MOVE]
            obs = camera.render(program.triangles(truth), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            scene = type_search.Scene(obs)
            base = scene.render(code, [0] * 3)
            compare = opening_choice.local_search.compare

            def reweight(actual, seen, left, right, held):
                result = compare(actual, seen, left, right, held)
                if left is base.image:
                    result["margin"] = -0.15
                return result

            with (
                patch.object(opening_choice.local_search, "compare", reweight),
                patch.object(opening_choice, "continuous", return_value=(base, {})),
            ):
                final, info = opening_choice._refine(code, obs, ("cross_family",), False, None)
            return final, info["small"][0]

        final, record = bounded(90, run)
        self.assertGreater(record["incumbent_margin"], 0.1)
        self.assertEqual(record["unchanged_margin"], -0.15)
        self.assertEqual(final[1][0], "countersink")

    def test_numerical_fields_and_one_typed_pattern_operation(self):
        truth = [STOCK, ["through", "top", -10, 0, 6], ["linear", 2, 20, 0], MOVE]
        bad = [STOCK, ["blind", "top", -10, 0, 6, 8], ["linear", 2, 20, 0], MOVE]
        result = opening_evidence.type_changes(truth, bad, truth, 1)
        self.assertEqual(result["through/6-8"]["fixed"], 1)
        self.assertEqual(result["through/6-8"]["n"], 1)
        self.assertEqual(opening_choice.width(["slot", "top", 0, 0, 20, 6, 8]), 6)
        fitted = [STOCK, ["through", "top", -8, 0, 6], ["linear", 2, 20, 0], MOVE]
        fields = opening_evidence._field_map(truth, fitted)
        self.assertEqual(fields["through.x", 1], (-10, -8, 1, 2))
        self.assertEqual(fields["yaw.angle", 3], (0, 0, 3, 1))

    def test_only_executed_small_flips_count_as_fixed_or_broken(self):
        truth = [STOCK, ["blind", "top", 0, 0, 6, 8], MOVE]
        wrong = [STOCK, ["point", "top", 0, 0, 6, 8], MOVE]
        edits = ["bottom_sibling"]
        picked = dict(index=1, action="bottom_sibling")
        for before, kind, counts in ((truth, "point", (0, 1)), (wrong, "blind", (1, 0))):
            fit = dict(
                continuous=before,
                small=[dict(picked, winner=kind, size="6-8")],
                replay={"bottom_sibling": {"actions": [picked]}},
            )
            row = opening_evidence.small_flip_changes(truth, fit, edits, 1)["flat/point/6-8"]
            self.assertEqual((row["fixed"], row["broke"]), counts)
            fit["replay"]["bottom_sibling"]["actions"] = []
            self.assertEqual(opening_evidence.small_flip_changes(truth, fit, edits, 1), {})

    def test_rotated_prisms_and_a_shallow_stock(self):
        def run():
            angles = []
            for stock in (STOCK, ["polygon", 5, 80, 30]):
                truth = [stock, ["yaw", 13.0], MOVE]
                code = [stock, ["yaw", 5.0], MOVE]
                obs = camera.render(
                    program.triangles(truth), dict(center_mm=np.zeros(3), pitch_mm=0.8)
                )
                scene = type_search.Scene(obs)
                base = scene.render(code, [0] * 3)
                angles.append(opening_choice._yaw(scene, base)[-2][1])
            for stock in (["cylinder", 76, 30], ["revolve", 76, 30, 55, 14]):
                pocket = ["pocket", "top", 12, -4, 18, 8, 7]
                code = [stock, pocket, MOVE]
                truth = [stock, pocket, ["yaw", 13.0], MOVE]
                obs = camera.render(
                    program.triangles(truth), dict(center_mm=np.zeros(3), pitch_mm=0.8)
                )
                scene = type_search.Scene(obs)
                base = scene.render(code, [0] * 3)
                angles.append(opening_choice._yaw(scene, base)[-2][1])
            stock = ["box", 80, 66, 2]
            row = ["through", "top", 0, 0, 6]
            code = [stock, row, MOVE]
            obs = camera.render(program.triangles(code), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            scene = type_search.Scene(obs)
            base = scene.render(code, [0] * 3)
            rec = opening_choice.small(
                scene, base, 1, [row], opening_choice.partitions(scene.fit)[1]
            )
            return angles, rec

        angles, rec = bounded(90, run)
        for a in angles:
            self.assertAlmostEqual(a, 13, delta=0.1)
        self.assertEqual(rec["failed_kinds"], [])
        self.assertEqual(len(rec["pairs"]), 10)

    def test_find_through_centre_outside_previous_search_box(self):
        def run():
            truth = [STOCK, ["through", "top", 16, -3, 8], MOVE]
            raw = [STOCK, ["through", "top", 5, 0, 6], MOVE]
            obs = camera.render(program.triangles(truth), dict(center_mm=np.zeros(3), pitch_mm=0.8))
            scene = type_search.Scene(obs)
            return opening_choice._through(scene, scene.render(raw, [0] * 3), 1, [raw[1]])[1]

        row = bounded(90, run)
        np.testing.assert_allclose(row[2:5], [16, -3, 8], atol=0.4)

    def test_reference_visibility_probe_preserves_residual_tilt(self):
        def run():
            seed = [61, 93000000]
            source = [STOCK, ["through", "top", 8, 5, 6], ["yaw", 9], ["move", 1, -2, 3]]
            mesh = program.triangles(source)
            truth, target, clean = scan_frame.capture(source, mesh, seed)
            with patch.object(opening_evidence.readable, "sample", return_value=(source, mesh)):
                tilt = opening_evidence._reference_pose(truth, seed)
            scene = type_search.Scene(clean)
            depth, hit = scene.render(truth, tilt).image
            jointly = hit & scene.seen
            return (
                np.max(np.abs(tilt)),
                np.quantile(abs(depth[jointly] - scene.depth[jointly]), 0.99),
                np.mean(hit == scene.seen),
            )

        tilt, error, agreement = bounded(90, run)
        self.assertGreater(tilt, 0)
        self.assertLess(error, 0.01)
        self.assertGreater(agreement, 0.9999)

    def test_mandatory_questions_and_gated_edits_replay(self):
        def run():
            truth = [STOCK, ["countersink", "top", 0, 0, 4, 0, 8, 3], MOVE]
            code = [STOCK, ["point", "top", 0, 0, 6, 9], MOVE]
            obs = camera.render(program.triangles(truth), dict(center_mm=np.zeros(3), pitch_mm=0.8))

            def probe(scene, draft):
                return {"verifiers": {"fixed": "pass" if draft.code[1][0] == "point" else "refuse"}}

            _, dev = opening_choice._refine(code, obs, (), True, probe)
            result, live = opening_choice._refine(code, obs, ("cross_family",), False, probe)
            return (
                result,
                dev["replay"]["cross_family"],
                live["replay"]["cross_family"],
                sorted(dev["replay"]),
            )

        result, dev, live, keys = bounded(90, run)
        self.assertEqual(result, live["code"])
        self.assertEqual(dev, live)
        self.assertEqual(len(keys), 2 ** len(opening_choice.EDITS))
        self.assertNotIn("add", keys)
        self.assertNotIn("rim", keys)
