import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import camera
from formacad.kernel import program
from formacad.kernel.deadline import bounded
from formacad.solvers import gated_search as gate, local_search, type_search
from scripts import gate_edits as tune

STOCK = ["box", 80, 70, 30]
MOVE = ["move", 0, 0, 0]
HOLE = ["point", "top", 0, 0, 16, 14]
TRUTH = [STOCK, HOLE, MOVE]
FROZEN = dict(edits=["sibling"], questions=[], threshold_mm=3.0)


def capture(code):
    return camera.render(program.triangles(code), dict(center_mm=np.zeros(3), pitch_mm=0.8))


class PolicyTests(unittest.TestCase):
    def test_exact_paired_gates_inclusive_and_missing_evidence(self):
        def passes(gain, loss):
            n = 1000 - gain - loss
            return tune.edit_gate([0] * gain + [1] * loss + [0] * n, [1] * gain + [0] * (loss + n))[
                "passed"
            ]

        self.assertTrue(passes(10, 5))
        self.assertFalse(passes(4, 0))
        self.assertFalse(passes(11, 6))
        self.assertTrue(tune.question_gate([1] * 20, [1] * 17 + [0] * 3)["passed"])
        self.assertFalse(tune.question_gate([1] * 20, [1] * 18 + [0] * 2)["passed"])
        self.assertFalse(tune.question_gate([1], [])["passed"])
        with self.assertRaises(ValueError):
            tune.edit_gate([1], [])

    def test_control_scope_and_duplicate_replays_cannot_enable_edits(self):
        for panel, origin in [("test", "learned"), ("dev", "supplied"), ("dev", "learned")]:
            with self.assertRaisesRegex(ValueError, "distinct learned"):
                tune.select([dict(panel=panel, origin=origin, sha="same")] * 1000)
        for override in [
            dict(edits=["add"]),
            dict(edits=["rim"]),
            dict(questions=["rim"]),
            dict(threshold_mm=float("nan")),
        ]:
            with self.assertRaises(ValueError):
                gate.validate(FROZEN | override)

    def test_threshold_uses_complete_returns_only_and_ties_stay(self):
        cases = [
            dict(tune.missing(), verified=True, complete=1, local=[dict(mm=i)]) for i in range(100)
        ]
        cases += [dict(cases[-1], complete=0)] * 12
        cases += [dict(cases[-1], complete=1, mandatory=[dict(kind="tiny_step")])] * 100
        policy, gates, n = tune.tune_questions(cases, [])
        self.assertEqual(n, 100)
        self.assertEqual(policy["threshold_mm"], 96)
        self.assertEqual(policy["questions"], ["local"])
        self.assertEqual(gates["local"]["held_complete"], 3)
        self.assertEqual(gate.route(cases[96], policy), "return")
        self.assertEqual(gate.route(cases[97], policy), "questions")
        self.assertEqual(gate.route(cases[97], policy, False), "return")
        self.assertEqual(gate.route(cases[-1], policy, False), "questions")
        self.assertEqual(gate.route(dict(cases[-1], verified=False), policy), "refuse")

    def test_marginal_questions_exclude_drafts_held_by_another_reason(self):
        def case(*kinds, complete=0):
            return dict(
                tune.missing(),
                verified=True,
                complete=complete,
                uncertain=[dict(kind=k) for k in kinds],
            )

        cases = [
            case(complete=1),
            case("bottom_type"),
            case("bottom_type", "step_type"),
            case("step_type", complete=1),
        ]
        policy, gates, _ = tune.tune_questions(cases, [])
        self.assertEqual(policy["questions"], ["bottom_type"])
        self.assertFalse(gates["step_type"]["passed"])

    def test_tiny_uses_mouth_and_strict_boundary(self):
        for op in gate.STEPS:
            code = [STOCK, [op, "bottom", 0, 0, 3, 0, 6, 2], MOVE]
            self.assertFalse(gate.tiny(code, 0.75))
            self.assertTrue(gate.tiny(code, 0.751))

    def test_residual_both_ray_colours_without_conflating_absent_depth(self):
        actual = np.zeros((6, 7, 7))
        seen = np.ones_like(actual, bool)
        predicted = actual.copy()
        predicted[0, 3, 3] = 3
        predicted[0, 3, 4] = -5
        predicted[0, 2, 2] = 100
        seen[0, 2, 2] = False
        score = gate.windows(actual, seen, (predicted, np.ones_like(seen)))
        self.assertEqual(score[0, 3, 3], 1.0)
        self.assertEqual(score[1:].max(), 0.0)

    def test_localizes_patterns_on_correct_side_view(self):
        def run():
            code = [STOCK, ["blind", "front", -20, 2, 8, 7], ["linear", 2, 40, 0], MOVE]
            scene = type_search.Scene(capture(code))
            draft = scene.render(code, [0] * 3)
            # Front looks along +Y. Image columns encode Z, rows encode X.
            scene.depth[4, 87:90, 65:68] += 5
            scene.depth[2, 87:90, 65:68] += 100
            return gate.local_scores(scene, draft)

        a, b = bounded(90, run)
        self.assertEqual(a["view"], 4)
        self.assertEqual(a["mm"], 0)
        self.assertAlmostEqual(b["mm"], 5)

    def test_addition_screen_requires_clear_collar_silhouette_and_stock(self):
        def run():
            scene = type_search.Scene(capture(TRUTH))
            base = scene.render(TRUTH, [0] * 3)
            screen = gate.AdditionScreen(scene, base)
            mask = np.zeros((128, 128), bool)
            mask[60:68, 90:98] = True
            assert screen.eligible(2, mask)
            assert not screen.eligible(2, np.roll(mask, -30, axis=1))
            assert not screen.eligible(2, np.roll(mask, 20, axis=1))
            screen.gap = 2
            assert not screen.eligible(2, mask)
            screen.gap = 0
            screen.agree[2] = False
            assert not screen.eligible(2, mask)
            return True

        self.assertTrue(bounded(90, run))

    def test_edited_draft_must_pass_its_own_full_verifier_and_no_add_at_inference(self):
        def run():
            obs = capture(TRUTH)
            raw = type_search.merged_start(TRUTH)
            with (
                patch.object(type_search.Scene, "verify", lambda _, d: d.code[1][0] == "blind"),
                patch.object(local_search, "addition", side_effect=AssertionError),
            ):
                return gate._refine(raw, obs, FROZEN, False)

        code, info = bounded(120, run)
        self.assertEqual(code[1][0], "point")
        self.assertTrue(info["continuous_accepted"])
        self.assertFalse(info["accepted"])
        self.assertEqual(info["without_local"], "refuse")

    def test_replay_matches_live_and_tiny_step_is_mandatory(self):
        def run():
            code = [STOCK, ["counterbore", "top", 0, 0, 3, 0, 6, 2], MOVE]
            obs = capture(code)
            _, development = gate._refine(code, obs, FROZEN, True)
            replay = gate.apply(development, FROZEN)
            live = gate._refine(code, obs, FROZEN, False)
            return replay, live

        (code, info), (other, live) = bounded(120, run)
        self.assertEqual(code, other)
        self.assertEqual(info["unresolved"], live["unresolved"])
        self.assertEqual(info["without_local"], "questions")
        self.assertEqual(info["unresolved"][0]["kind"], "tiny_step")

    def test_sequential_edits_use_last_enabled_comparator_and_keep_every_attempt(self):
        rows = []
        for i in range(1000):
            options = {}
            for edits in gate.subsets(gate.EDITS):
                exact = int(
                    ("sibling" in edits and i < 6)
                    or ("count" in edits and 6 <= i < 10)
                    or ("remove" in edits and 10 <= i < 15)
                )
                options[gate.key(edits)] = dict(tune.missing(), exact=exact)
            options.update(add=tune.missing(), restricted=tune.missing())
            fit = dict(replay=options) if i < 999 else dict(failure="TimeoutError")
            rows.append(dict(panel="dev", origin="learned", sha=str(i), fit=fit))
        result = tune.select(rows)
        self.assertEqual(result["policy"]["edits"], ["sibling", "remove"])
        self.assertEqual(result["edits"]["remove"]["before"], 6)
        self.assertEqual(result["final"]["exact"], 11)
        self.assertEqual(result["final"]["n"], 1000)
        self.assertEqual(result["failures"], dict(TimeoutError=1))

    def test_repair_never_silently_deletes(self):
        def run():
            blank = [STOCK, MOVE]
            code = [STOCK, ["through", "top", 999, 0, 6], MOVE]
            return gate._refine(code, capture(blank), FROZEN, False)

        _, info = bounded(90, run)
        self.assertTrue(info["repaired"])
        self.assertEqual(info["unresolved"][0]["kind"], "invalid cut removed")
        self.assertEqual(info["without_local"], "questions")

    def test_failed_outline_diagnostic_cannot_discard_live_draft(self):
        def run():
            with patch.object(
                gate, "AdditionScreen", side_effect=ValueError("expected one valid solid")
            ):
                return gate._refine(TRUTH, capture(TRUTH), FROZEN, True)

        _, info = bounded(90, run)
        self.assertTrue(info["continuous_accepted"])
        self.assertEqual(info["addition"]["screen_failure"], "expected one valid solid")
        for arm in ("add", "restricted"):
            self.assertEqual(info["replay"][arm], info["replay"]["continuous"])
