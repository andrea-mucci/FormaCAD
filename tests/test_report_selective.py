"""Small invented cohorts for the paired rescan report. No model or capture needed."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts import report_selective as report, selective_panel


SIZES = dict.fromkeys(selective_panel.SIZE, 3)


def arm(scope):
    return dict(
        failure=None,
        complete=int(not scope),
        exact=int(not scope),
        geometry_v3=1,
        verified=dict.fromkeys(report.MODES, 1),
        returned=dict.fromkeys(report.MODES, 1),
        openings={}
        if scope
        else dict(
            smallest="<4",
            bins={
                "<4": dict(n=1, final_right=1),
                "4-6": dict(n=2, final_found=1, final_right=1),
                "6-8": dict(n=1, final_found=1, final_right=1),
                "8-12": dict(n=1, final_right=1),
            },
        ),
        types={} if scope else dict(step=[1, 2], pocket=[1, 1]),
        veto="private placeholder",
    )


def fixtures(sizes=SIZES):
    for name, n in sizes.items():
        scope = name in selective_panel.SCOPE
        for index in range(n):
            for seed in report.SEEDS:
                yield dict(
                    panel=name,
                    seed=seed,
                    index=index,
                    group=report.prior.SCOPE[name][selective_panel.scope_key(name, index)[0] // 20]
                    if scope
                    else "",
                    executable=1,
                    raw_exact=int(not scope),
                    raw_failure=None,
                    continuous=int(not scope),
                    failure=None,
                    windows=2,
                    selected=int(index == 0),
                    arms={k: arm(scope) for k in (report.ARMS if name == "test" else report.MAIN)},
                )


def tally(rows):
    return report.summarize(rows, SIZES, draws=128)


class SelectiveReport(unittest.TestCase):
    def test_denominators_and_privacy(self):
        rows = list(fixtures())
        rows[0]["raw_failure"] = "private error"
        rows[0]["raw_exact"] = 0
        with patch.object(selective_panel, "SIZE", SIZES):
            text = report.render(iter(rows))
        self.assertIn("5,000 paired design bootstrap draws", text)
        self.assertIn(
            "| pooled | selective | 9/9 (100.00%) | 9/9 (100.00%) | 9/9 (100.00%) | 18/27 (66.67%) | 9/18 (50.00%) | 9/9 (100.00%)",
            text,
        )
        self.assertIn(
            "| test pooled | 9/9 (100.00%) | 3/9 (33.33%) | 15/18 (83.33%) | 24,576 |", text
        )
        self.assertIn("| V2 native | V4 targeted | V5 targeted | V5 all windows |", text)
        self.assertIn("| test | 9 | 1 |", text)
        self.assertNotIn("private", text)

    def test_cluster_sampling_keeps_all_seeds_and_recomputes_conditional_rates(self):
        rows = list(fixtures())
        for row in rows:
            if row["panel"] == "test":
                row["selected"] = 1
                a = row["arms"]["selective"]
                if row["index"] == 0:
                    a["complete"] = 0
                    a["types"]["step"][0] += 1
                    a["openings"]["bins"]["4-6"].update(final_found=2, final_right=2)
                if row["seed"] == 6100 and row["index"] == 0:
                    a["geometry_v3"] = 0
                keep = row["seed"] == 6101 or (row["index"] == 0 and row["seed"] == 6100)
                a["verified"]["reliable"] = a["returned"]["reliable"] = keep
        result = tally(rows)
        self.assertEqual(result, tally(reversed(rows)))
        test = result["panels"]["test"]
        c = test["total"]["selective"]
        self.assertEqual(
            (c["reliable_returned"], c["reliable_wrong"], c["reliable_missed"]), (4, 1, 1)
        )
        # If k copies of design zero appear, all three seeds switch completion.
        k = (np.random.default_rng(64).integers(3, size=(128, 3)) == 0).sum(axis=1)
        for comparator in ("native", "blanket", "previous"):
            delta = test["delta"][comparator]
            for key, change in (("complete", -k / 3), ("step", k / 6), ("right", k / 9)):
                np.testing.assert_allclose(
                    delta[key]["bounds"], np.quantile(change, [0.025, 0.975])
                )
        for other in ("native", "blanket", "previous"):
            c = test["total"][other]
            self.assertEqual((c["step_gained"], c["step_lost"]), (3, 0))
            self.assertEqual((c["complete_gained"], c["complete_lost"]), (0, 3))
        difference = test["delta"][("selective", "guard"), ("selective", "reliable")]
        self.assertAlmostEqual(difference["risk"]["estimate"], 1 / 4 - 1 / 9)
        self.assertEqual(difference["incidence"]["estimate"], 0)
        np.testing.assert_allclose(
            difference["risk"]["bounds"], np.quantile(k / (3 + k) - k / 9, [0.025, 0.975])
        )

    def test_sparse_scope_bands_and_no_returns(self):
        sizes = dict(SIZES, mouth=360)
        rows = list(fixtures(sizes))
        for row in rows:
            if row["panel"] == "mouth":
                for a in row["arms"].values():
                    a["verified"] = dict(guard=True, reliable=False)
                    a["returned"] = dict(guard=row["index"] == 0, reliable=False)
                    a["geometry_v3"] = 0
        result = report.summarize(rows, sizes, draws=128)
        mouth = result["panels"]["mouth"]
        delta = mouth["delta"][("native", "guard"), ("selective", "reliable")]
        self.assertIsNone(delta["risk"]["estimate"])
        self.assertEqual(delta["incidence"]["estimate"], -1 / 360)
        self.assertNotIn("typed", delta)
        self.assertEqual(mouth["classes"]["rounded-rectangle-pocket", "native"]["n"], 360)
        self.assertEqual(mouth["classes"]["cone-bottom-counterbore", "selective"]["n"], 360)
        text = report.markdown(result)
        self.assertIn("0/0 (undefined)", text)
        self.assertIn("| mouth | first 160 | 3/3/480 | 0/0/480 |", text)

    def test_scorer_failure_after_routing_counts_as_wrong(self):
        rows = list(fixtures())
        r = rows[0]["arms"]["selective"]
        r.update(failure="scoring", complete=0, exact=0, geometry_v3=None)
        counts = tally(rows)["panels"]["test"]["total"]["selective"]
        self.assertEqual((counts["n"], counts["arm_failed"], counts["complete"]), (9, 1, 8))
        self.assertEqual((counts["reliable_wrong"], counts["reliable_returned"]), (1, 9))

    def test_reject_incomplete_or_inconsistent_grid(self):
        rows = list(fixtures())
        for change, message in (
            (rows[1:], "incomplete"),
            ([*rows, rows[0]], "duplicate"),
            ([{**rows[0], "seed": 6002}, *rows[1:]], "unexpected"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                tally(change)
        for windows, selected in ((2, 2), (0, 1), (3, -1)):
            with self.assertRaisesRegex(ValueError, "budget"):
                tally([{**rows[0], "windows": windows, "selected": selected}, *rows[1:]])
        for key, value, message in (
            ("geometry_v3", None, "ungraded"),
            ("verified", dict.fromkeys(report.MODES, 0), "invalid decision"),
            ("returned", dict(guard=0, reliable=1), "veto"),
            ("types", dict(step=[1, 2]), "disagree"),
            ("types", dict(through=[1, 2], pocket=[1, 1]), "misaligned arm"),
        ):
            rows = list(fixtures())
            rows[0]["arms"]["selective"][key] = value
            with self.assertRaisesRegex(ValueError, message):
                tally(rows)
        rows = list(fixtures())
        for a in rows[0]["arms"].values():
            a["types"] = dict(through=[1, 2], pocket=[1, 1])
        with self.assertRaisesRegex(ValueError, "misaligned seed"):
            tally(rows)
        rows = list(fixtures())
        rows[3]["arms"]["selective"]["complete"] = 0
        with self.assertRaisesRegex(ValueError, "without a rescan"):
            tally(rows)
        rows[0]["arms"].pop("previous")
        with self.assertRaisesRegex(ValueError, "incomplete policy"):
            tally(rows)
