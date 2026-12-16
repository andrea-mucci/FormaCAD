"""Refusals must not hide lost useful drafts on a vocabulary-matched pair."""

import unittest

from scripts import check_familiar, report_references


class FamiliarAudit(unittest.TestCase):
    def test_denominators_and_matched_success(self):
        requests = check_familiar.cases()
        self.assertEqual(len(requests), 96)
        rows = []
        for i, request in enumerate(requests):
            # Two drafts followed by two refusals. Positive requests and
            # unsupported counterparts alternate. No pair is fully correct.
            result = dict(returned=i % 4 < 2, exact=i % 4 in (0, 3))
            row = dict(family=request.family, unknown=0, prior_unknown=0)
            for arm in check_familiar.ARMS:
                row[arm] = [result] * (3 if arm in {"previous", "network"} else 1)
            rows.append(row)
        counts = check_familiar.totals(rows)
        self.assertEqual(
            counts["all"]["consensus"], dict(n=48, exact=24, wrong=0, unsafe=24, both=0)
        )
        self.assertEqual(counts["shaft"]["network"]["n"], 72)
        self.assertEqual(counts["all"]["network"]["unsafe"], 72)
        rows[-1]["unknown"] = 1
        with self.assertRaises(ValueError):
            check_familiar.totals(rows)
        rows[-1]["unknown"] = 0
        rows[1]["network"].pop()
        with self.assertRaises(ValueError):
            check_familiar.totals(rows)

    def test_report_requires_all_arms(self):
        with self.assertRaisesRegex(ValueError, "inconsistent comparison"):
            next(report_references.render(dict(vocab=[1, 2], complete=dict(arms={})), {}, {}))
        self.assertEqual(set(report_references.LABELS), set(check_familiar.study.SCOPE_ARMS))
        self.assertTrue(set(check_familiar.ARMS) <= set(report_references.LABELS))
        with self.assertRaises(ValueError):
            report_references.table(["A", "B"], [[1]])
