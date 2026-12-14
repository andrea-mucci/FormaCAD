"""Exhaustive replay, sign gates and pooled policy boundary conditions."""

from itertools import product
import json
import random
import unittest
from unittest.mock import patch

from formacad.eval import return_policy
from formacad.inspect import scan_screen
from formacad.solvers import gated_search, opening_choice


MODES = scan_screen.VERIFIERS
LEGACY = dict.fromkeys(MODES, False)


def draft(panel="dev", complete=1, geometry=1, **signals):
    evidence = scan_screen.failure(dropout_aware=True)
    evidence["verifiers"] = dict.fromkeys(MODES, "pass")
    return (
        dict(
            panel=panel,
            complete=complete,
            geometry_v3=geometry,
            inspection=evidence,
            mandatory=False,
            uncertain=[],
            confidence=1.0,
            other=0.0,
        )
        | signals
    )


class ReturnPolicy(unittest.TestCase):
    def test_equalities_count_and_routing_never_reads_grades(self):
        rows = [draft()] * 87 + [draft(complete=0)] * 11 + [draft("dev", 0, 0)] * 2
        rows += [draft("dev_near")] * 49 + [draft("dev_near", 0, 0)]
        result = return_policy.search(rows, LEGACY)
        stats = result["result"]
        self.assertEqual(stats["tier"], "target")
        self.assertEqual((stats["returned"], stats["complete"], stats["v3"]), (100, 87, 98))
        self.assertEqual(stats["worst"], 0.02)
        policy = json.loads(json.dumps(result["policy"]))
        policy.update(other=0.3, confidence=0.8, questions=["tiny_step"])
        row = draft(confidence=0.8, other=0.3)
        for field in ("panel", "complete", "geometry_v3"):
            del row[field]
        row["inspection"]["checks"]["s1"] = policy["thresholds"]["s1"]
        self.assertEqual(return_policy.route(row, policy), "return")
        for signal in (
            dict(confidence=0.79),
            dict(other=0.31),
            dict(uncertain=["tiny_step"]),
            dict(mandatory=True),
        ):
            self.assertEqual(return_policy.route(dict(row, **signal), policy), "ask")
        policy["supported"] = True
        self.assertEqual(return_policy.route(row, policy), "refuse")
        self.assertEqual(return_policy.route(dict(row, other=0.31), policy), "ask")
        self.assertEqual(
            return_policy.route(dict(row, unsupported=True, mandatory=True), policy), "ask"
        )

    def test_question_gate_counts_only_avoidable_errors_but_uses_all_attempts(self):
        wrong = draft("dev_near", 0, 0, confidence=0.45, other=0.35)
        rows = [draft()] * 990 + [wrong] * 5 + [dict(wrong, mandatory=True)] * 5
        result = return_policy.search(rows, LEGACY)
        self.assertEqual(result["result"]["worst"], 0)
        self.assertEqual(result["result"]["tier"], "target")
        gates = result["gates"]["fixed"]
        for name in ("other", "confidence"):
            gate = gates[name][-1]
            self.assertEqual((gate["gain"], gate["loss"], gate["n"]), (5, 0, 1000))
            self.assertEqual(gate["p"], 1 / 32)
            self.assertTrue(gate["passed"])
        # A refused attempt increments the denominator without creating a gain.
        refused = dict(wrong, inspection=scan_screen.failure(dropout_aware=True), geometry_v3=None)
        failed = return_policy.search([*rows, refused], LEGACY)
        self.assertEqual(failed["result"]["tier"], "fallback")
        self.assertEqual(failed["result"]["scope"]["dev_near"]["wrong"], 5)
        self.assertFalse(failed["gates"]["fixed"]["other"][-1]["passed"])

    def test_fallback_minimises_worst_panel_across_options_at_quarter_coverage(self):
        weak = dict(uncertain=["small_type"])
        ordinary = [draft()] * 25 + [draft(**weak)] * 75
        scope = [draft("dev_near", 0, 0)] + [draft("dev_near", 0, 0, **weak)] * 9
        # The second panel has more attempts, but fewer errors per attempt.
        scope += [draft("dev_extra", 0, 0)] * 3 + [draft("dev_extra")] * 47
        fallback = return_policy.search(ordinary + scope, LEGACY)
        fallback["policy"]["edits"] = "filtered"
        self.assertEqual(fallback["result"]["tier"], "fallback")
        self.assertEqual(fallback["result"]["minimum_worst_25"], 0.1)
        self.assertEqual(fallback["result"]["returned"], 25)
        unrestricted = return_policy.search(
            [dict(r, uncertain=[]) for r in ordinary + scope], LEGACY
        )
        merged = return_policy.merge([unrestricted, fallback])
        self.assertEqual(merged["policy"]["edits"], "filtered")
        self.assertEqual(merged["frontier"][0]["returned"], 100)
        with self.assertRaises(ValueError):
            return_policy.merge([fallback, return_policy.search(ordinary + scope[:-1], LEGACY)])

    def test_bitsets_match_naive_replay_and_unconstrained_frontier(self):
        grids = dict(s1=(1, 0.4), s4=(None, 0), radial=(None, 1), wall=(None, 0.15))
        rng = random.Random(6200)
        active = dict(LEGACY, offset=True)
        rows = []
        for panel, count in (("dev", 107), ("dev_near", 33), ("dev_mouth", 50)):
            for i in range(count):
                row = draft(panel, int(i % 9 != 0), int(i % (34 if panel == "dev" else 7) != 0))
                screen = row["inspection"]
                for k, (_, cutoff) in grids.items():
                    if rng.random() < 0.3:
                        screen["checks"][k] = cutoff + 0.01
                for mode in MODES:
                    key = "supported_verifiers" if active[mode] else "verifiers"
                    screen[key][mode] = "pass" if rng.random() < 0.94 else "unavailable"
                row["uncertain"] = [q for q in opening_choice.QUESTIONS if rng.random() < 0.2]
                if not row["geometry_v3"]:
                    row["uncertain"].append("tiny_step")
                rows.append(row)
        with patch.object(return_policy, "CHECKS", grids):
            result = return_policy.search(rows, active)
        # Specialist probabilities are all neutral here, so all feasible
        # thresholds reduce to the same question decisions.
        best = ()
        points = set()
        for mode, names, values in product(
            MODES, gated_search.subsets(opening_choice.QUESTIONS), product(*grids.values())
        ):
            policy = dict(
                verifier=mode,
                supported=active[mode],
                questions=names,
                confidence=0,
                other=1,
                thresholds={k: t for k, t in zip(grids, values, strict=True) if t is not None},
            )
            accepted = [r for r in rows if return_policy.route(r, policy) == "return"]
            n = sum(r["panel"] == "dev" for r in accepted)
            typed = sum(r["complete"] for r in accepted if r["panel"] == "dev")
            v3 = sum(r["geometry_v3"] for r in accepted if r["panel"] == "dev")
            if not n:
                continue
            points.add((n, typed / n))
            worst = max(
                sum(r["panel"] == panel and not r["geometry_v3"] for r in accepted) / count
                for panel, count in (("dev_near", 33), ("dev_mouth", 50))
            )
            if typed / n >= 0.87 and v3 / n >= 0.98 and worst <= 0.02:
                best = max(best, (n, typed, v3, -worst))
        stats = result["result"]
        self.assertEqual((stats["returned"], stats["complete"], stats["v3"], -stats["worst"]), best)
        expected = {
            (n, rate)
            for n, rate in points
            if not any((m > n and pct >= rate) or (m >= n and pct > rate) for m, pct in points)
        }
        got = {(r["returned"], r["complete"] / r["returned"]) for r in result["frontier"]}
        self.assertEqual(got, expected)

    def test_only_development_and_no_empty_quality_claim(self):
        for panel in ("test", "near", "dev_bias", "dev_spikes", "dev_correlated"):
            with self.assertRaises(ValueError):
                return_policy.search([draft(), draft(panel)], LEGACY)
        rows = [draft(mandatory=True), draft("dev_near", mandatory=True)]
        result = return_policy.search(rows, LEGACY)
        self.assertEqual(result["result"]["tier"], "infeasible")
        self.assertIsNone(result["result"]["minimum_worst_25"])
        self.assertEqual(result["frontier"], [])
