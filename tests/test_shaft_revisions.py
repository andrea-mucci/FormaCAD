"""Supplied-measurement tests, independent of training or text decoding."""

from collections import Counter
import unittest
from unittest.mock import patch

from formacad.eval import design_retention, design_revisions
from scripts import check_shaft_revisions as revisions


class ShaftRevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = revisions.shaft_revisions()

    def sample(self, field, spacer, kind="corrected"):
        return next(
            c
            for c in self.cases
            if c.field == field and ("spacer" in c.target.ops) == spacer and c.kind == kind
        )

    def test_locked_panel_single_dimension_protocol(self):
        self.check_protocol(self.cases, design_revisions, tolerance_edits=8)
        self.check_protocol(
            revisions.shaft_revisions(retention=True), design_retention, tolerance_edits=11
        )

    def check_protocol(self, cases, source, tolerance_edits):
        targets = {
            r["pair"]: r["target"]
            for r in source.records()
            if r["family"] == "shaft" and r["issue"] == "complete"
        }
        self.assertEqual(len(cases), 96)
        self.assertEqual({case.pair for case in cases}, set(targets))
        self.assertEqual(
            Counter(c.kind for c in cases),
            {
                "ordinary": 32,
                "retained": 32,
                "corrected": 32,
            },
        )
        limits = [c for c in cases if c.field == "tolerance"]
        self.assertEqual(len(limits), tolerance_edits)
        self.assertEqual(sum(c.kind == "corrected" for c in limits), 3)
        for case in cases:
            meta = source.metadata(case.pair)
            self.assertEqual(case.target, targets[case.pair])
            self.assertEqual(case.original.ops, case.target.ops)
            before, after = case.original.values, case.target.values
            self.assertEqual([k for k in before if before[k] != after[k]], [meta["field"]])
            self.assertEqual((case.kind, case.field), (meta["kind"], meta["field"]))
            if case.kind == "corrected":
                self.assertEqual(before[case.field], meta["obsolete"])
            else:
                self.assertAlmostEqual(
                    before[case.field] - after[case.field], revisions._OFFSETS_MM[case.field]
                )
            self.assertTrue(revisions._linked_edit(case.original, case.target, case.field))

    def test_bounded_native_edits_and_reopen(self):
        # Exercise an axial change with a spacer, a shared gap without a spacer,
        # and a metadata-only change. The full panel is a separate diagnostic.
        sample = [
            self.sample("height", True, "ordinary"),
            self.sample("clearance", False, "retained"),
            self.sample("tolerance", True),
        ]
        result = revisions.benchmark(sample)
        self.assertEqual(result["passed"], 3, result)
        self.assertEqual(result["failed"], 0)
        for key in revisions._CHECKS:
            self.assertEqual(result[key], 3, key)
        self.assertEqual(result["geometry_edits"], 2)
        self.assertEqual(result["metadata_only_edits"], 1)
        self.assertEqual(result["stale_rejected"], 2)
        self.assertEqual(result["stale_accepted"], 0)
        self.assertEqual(result["metadata_only_accepted"], 1)
        self.assertEqual(result["by_kind"]["corrected"]["metadata_only_accepted"], 1)

    def test_partial_or_unrelated_failures_do_not_count_as_rejections(self):
        case = self.sample("height", True)
        good = revisions._expected(case.target)
        stale = dict(good, bushing_upper=False, bushing_lower=False, spacer=False)
        for bad in (
            {},
            {"components": False},
            dict(stale, topology=False),
            dict(stale, shaft=False),
            dict(stale, spacer=True),
            good,
        ):
            row = {"original_step": True}
            revisions._stale(case, bad, row)
            self.assertFalse(row["stale_as_expected"])
            self.assertFalse(row["stale_rejected"])
            self.assertEqual(row["stale_accepted"], bad == good)
        row = {"original_step": False}
        revisions._stale(case, stale, row)
        self.assertFalse(row["stale_rejected"])

    def test_timeout_and_worker_error_keep_denominators_and_clean_up(self):
        sample = [self.sample("wall", False), self.sample("tolerance", False)]
        with (
            patch.object(revisions.check_readability, "cool") as cool,
            patch.object(
                revisions.deadline, "bounded", side_effect=[TimeoutError(), RuntimeError()]
            ) as bounded,
        ):
            result = revisions.benchmark(sample)
        self.assertEqual(cool.call_count, 2)
        for call in bounded.call_args_list:
            self.assertFalse(call.args[-1].exists())
        self.assertEqual(result["attempted"], 2)
        self.assertEqual(result["failed"], 2)
        self.assertEqual(result["geometry_edits"], 1)
        self.assertEqual(result["metadata_only_edits"], 1)
        self.assertEqual(result["timeouts"], 1)
        self.assertEqual(result["worker_errors"], 1)
        self.assertEqual(result["stale_rejected"], 0)
        self.assertEqual(result["metadata_only_accepted"], 0)
