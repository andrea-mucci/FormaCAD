"""Use invented grades to check pairing, abstention and missing denominator handling."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import report_replication as report


SIZES = dict.fromkeys(report.PANELS, 3)


def example(panel, index, seed):
    scope = panel in report.SCOPE
    counts = {
        "<4": dict(n=1, final_right=1),
        "4-6": dict(n=2, final_found=1, final_right=1),
        "6-8": dict(n=1, final_right=1),
        "8-12": dict(n=1, final_right=1),
    }
    return dict(
        panel=panel,
        index=index,
        seed=seed,
        group=report.SCOPE[panel][index] if scope else "",
        failure=None,
        raw_exact=int(not scope),
        executable=1,
        continuous=int(not scope),
        exact=int(not scope),
        complete=int(not scope),
        openings={} if scope else dict(smallest="<4", bins=counts),
        geometry_v3=1,
        verified=dict.fromkeys(report.MODES, 1),
        returned=dict.fromkeys(report.MODES, 1),
        ignored="private placeholder",
    )


def fixtures():
    return [
        example(name, i, seed) for name, n in SIZES.items() for i in range(n) for seed in report.ALL
    ]


def tally(rows):
    return report.summarize(rows, SIZES, draws=128)


class ReplicationReport(unittest.TestCase):
    def test_render_uses_validated_reader_without_including_private_details(self):
        from scripts import replication_panel, replication_study

        self.assertEqual(report.MODES, replication_study.MODES)
        self.assertEqual(report.ALL, tuple(int(k[-4:]) for k in replication_study.LABELS))
        self.assertEqual(set(report.PANELS), set(replication_panel.SIZE))
        rows = fixtures()
        rows[0].update(raw_failure="private failure", raw_exact=0, executable=0)
        with (
            patch.object(replication_panel, "SIZE", SIZES),
            patch.object(replication_study, "rows", return_value=iter(rows)) as reader,
        ):
            text = report.render(Path("."))
        reader.assert_called_once_with(Path("."))
        self.assertIn("5,000 paired design bootstrap draws", text)
        self.assertIn("| test | 1/0/0/3 |", text)
        self.assertNotIn("private", text)

    def test_paired_design_bootstrap_recomputes_each_conditional_fraction(self):
        rows = fixtures()
        for r in rows:
            i, seed = r["index"], r["seed"]
            if seed in report.SEEDS["P2"]:
                r["complete"] = int(i > 0) if r["panel"] == "test" else r["complete"]
                r["returned"]["guard"] = seed == 6002 or (seed == 6001 and i == 0)
                r["geometry_v3"] = int(seed != 6001)
        summary = tally(rows)
        self.assertEqual(summary, tally(reversed(rows)))
        test = summary["panels"]["test"]
        counts = test["groups"]["P2"]
        self.assertEqual(counts["guard_returned"], 4)
        self.assertEqual(counts["guard_wrong"], 1)
        delta = test["delta"]
        self.assertAlmostEqual(delta["complete"]["estimate"], 1 / 3)
        self.assertAlmostEqual(delta["guard_coverage"]["estimate"], 5 / 9)
        self.assertAlmostEqual(delta["guard_risk"]["estimate"], -1 / 4)
        self.assertAlmostEqual(delta["guard_incidence"]["estimate"], -1 / 9)
        # A draw with k copies of design zero includes all three seeds for each copy.
        k = (np.random.default_rng(63).integers(3, size=(128, 3)) == 0).sum(axis=1)
        np.testing.assert_allclose(delta["complete"]["bounds"], np.quantile(k / 3, [0.025, 0.975]))
        np.testing.assert_allclose(
            delta["guard_risk"]["bounds"], np.quantile(-k / (3 + k), [0.025, 0.975])
        )
        self.assertEqual(delta["legacy_coverage"]["bounds"], [0.0, 0.0])
        text = report.markdown(summary)
        self.assertNotIn("private placeholder", text)
        self.assertIn("1/4 (25.00%) | 1/9 (11.11%)", text)
        self.assertIn("2/3 (66.67%)", text)

    def test_same_draft_switches_and_rare_return_exclusions(self):
        rows = fixtures()
        for r in rows:
            if r["panel"] == "mouth":
                first = r["index"] == 0
                r["geometry_v3"] = int(not first)
                r["verified"] = dict(legacy=not first, supported=first, guard=False)
                r["returned"] = dict(r["verified"])
        summary = tally(rows)
        mouth = summary["panels"]["mouth"]
        c = mouth["groups"]["P2"]
        self.assertEqual(c["legacy", "supported", "returned", 1], 3)
        self.assertEqual(c["legacy", "supported", "returned", -1], 6)
        self.assertEqual(c["legacy", "supported", "wrong", 1], 3)
        changed = mouth["changes"]["P2", "legacy", "supported", "risk"]
        self.assertEqual(changed["estimate"], 1.0)
        self.assertGreater(changed["undefined"], 0)
        self.assertIsNone(changed["bounds"])
        self.assertIsNone(mouth["delta"]["supported_typed"]["estimate"])
        self.assertIsNone(mouth["delta"]["guard_risk"]["estimate"])
        self.assertEqual(mouth["delta"]["guard_incidence"]["estimate"], 0)
        text = report.markdown(summary)
        self.assertIn("0/0 (undefined)", text)
        self.assertIn("| mouth | P2 | legacy → supported | — | 3/0 | 3/6 | 3/0 |", text)
        self.assertIn("| near | near-ellipse | 0/3/3 | 0/3/3 |", text)

    def test_failed_attempts_and_missing_openings_remain_in_denominators(self):
        rows = fixtures()
        r = rows[0]
        r.update(
            failure="interrupted",
            complete=0,
            exact=0,
            continuous=0,
            verified=dict.fromkeys(report.MODES, 0),
            returned=dict.fromkeys(report.MODES, 0),
            geometry_v3=None,
        )
        for item in r["openings"]["bins"].values():
            item.update(final_found=0, final_right=0)
        c = tally(rows)["panels"]["test"]["seeds"][6001]
        self.assertEqual((c["failed"], c["interrupted"], c["n"]), (1, 1, 3))
        self.assertEqual((c["small_exact"], c["small"]), (2, 3))
        self.assertEqual((c["right"], c["openings"]), (4, 9))
        self.assertEqual((c["guard_wrong"], c["guard_returned"]), (0, 2))
        r.update(failure=None)
        self.assertEqual(tally(rows)["panels"]["test"]["seeds"][6001]["failed"], 0)

    def test_reject_incomplete_or_corrupt_pairs(self):
        rows = fixtures()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            tally(rows + [rows[0]])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tally(rows[1:])
        with self.assertRaisesRegex(ValueError, "unexpected"):
            tally([{**rows[0], "seed": 6004}, *rows[1:]])
        with self.assertRaisesRegex(ValueError, "ungraded"):
            tally([{**rows[0], "geometry_v3": None}, *rows[1:]])
        with self.assertRaisesRegex(ValueError, "invalid decision"):
            tally([{**rows[0], "verified": dict.fromkeys(report.MODES, 0)}, *rows[1:]])
        with self.assertRaisesRegex(ValueError, "guard"):
            tally(
                [{**rows[0], "returned": dict(legacy=True, supported=False, guard=True)}, *rows[1:]]
            )
        rows[0]["openings"]["bins"]["6-8"]["n"] += 1
        with self.assertRaisesRegex(ValueError, "misaligned"):
            tally(rows)
