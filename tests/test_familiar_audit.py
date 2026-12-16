"""Refusals must not hide lost useful drafts on a vocabulary-matched pair."""

import unittest
from unittest.mock import patch

from formacad.inspect import design_measurements
from scripts import check_familiar, report_references


class FamiliarAudit(unittest.TestCase):
    def test_retention_uses_each_locked_policy_with_both_reviewers(self):
        panel = check_familiar.cases(retention=True)
        self.assertEqual(len(panel), 96)
        case = panel[0]
        draft = check_familiar.design_text.Proposal(case.target, "draft")
        refusal = check_familiar.design_text.Proposal(None, "uncertain")
        rows = [{}]
        for current in (False, True):
            policy = dict(votes=3, threshold=0.95 if current else 0.8)
            with (
                patch.object(
                    check_familiar.consensus, "load", return_value=([None] * 3, [], policy)
                ) as load,
                patch.object(check_familiar.check_readability, "cool"),
                patch.object(check_familiar.design_text, "predict", return_value=[draft]),
                patch.object(check_familiar.design_scope, "decide", return_value=refusal) as prior,
                patch.object(design_measurements, "decide", return_value=draft) as main,
            ):
                check_familiar._apply([case], rows, "folder", current=current, retention=True)
                load.assert_called_once_with("folder", amendments=not current, retention=current)
                for guard in (prior, main):
                    self.assertEqual(guard.call_args.kwargs, policy)
                    self.assertEqual(guard.call_args.args[1], [draft] * 3)
        for arm in ("previous_consensus", "legacy_guard"):
            self.assertFalse(rows[0][arm][0]["exact"])
        for arm in ("updated_guard", "consensus"):
            self.assertTrue(rows[0][arm][0]["exact"])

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
