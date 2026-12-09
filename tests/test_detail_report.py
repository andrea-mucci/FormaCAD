import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import report_detail as report


class DetailReport(unittest.TestCase):
    def test_paired_gains_and_missing_drafts(self):
        rows = [
            dict(
                panel="dev",
                group="",
                cuts=1,
                draft=dict(code=[]),
                raw={},
                continuous=dict(exact=1),
                final=dict(geometry=1),
                fit=dict(changed_type=True, tried=3, failed_candidates=1),
            ),
            dict(
                panel="dev",
                group="",
                cuts=2,
                draft=dict(code=None),
                raw={},
                continuous={},
                final={},
                fit={},
            ),
        ]
        result = report.stage_stats(rows, False)["final"]["dev"]
        self.assertEqual((result["n"], result["failed"], result["changed"]), (2, 1, 1))
        self.assertEqual((result["exact_lost"], result["geometry_gained"]), (1, 1))
        self.assertEqual(report.frac(result, "invalid", "tried"), "1/3")
        self.assertEqual(report.percent(result, "returned_geometry", "returned"), "—")

    def test_paired_search_rejects_mismatched_starts(self):
        a = dict(index=1, start=[1], restored=True)
        b = dict(index=2, start=[2], restored=False)
        self.assertEqual(
            report.paired_siblings([a, b], [dict(a, restored=False), dict(b, restored=True)]),
            (1, 1),
        )
        with self.assertRaises(ValueError):
            report.paired_siblings([a], [dict(a, start=[3])])

    def test_post_selection_rim_and_coarse_counts(self):
        truth = [["box", 40, 40, 20], ["blind", "top", 0, 0, 8, 7], ["move", 0, 0, 0]]
        draft = [truth[0], ["point", *truth[1][1:]], truth[2]]
        row = dict(
            raw=dict(executable=1),
            draft=dict(code=draft),
            continuous=dict(exact=1),
            final=dict(exact=0),
            fit=dict(changed_type=True, proposed_action="rim"),
        )
        choice = dict(arm="AR", count=96000, presentations=2400000, merged=True)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(report.panel.SIZE, dev=1, test=1):
            root = Path(tmp)
            (root / "panel").mkdir()
            for seed in range(5800, 5804):
                key = report.panel.key("dev" if seed == 5800 else "test", 0)
                np.savez(root / "panel" / (key + ".npz"), metadata=json.dumps(dict(truth=truth)))
                folder = root / "scores" / report.check_detail.name("AR", 96000, 2400000, seed)
                folder.mkdir(parents=True)
                (folder / (key + ".json")).write_text(json.dumps(row))
            output = report.diagnostics(root, choice)
            self.assertIn("| 5801 | 1 | 1 | 0 | 1 | 1 |", output)

    def test_compact_aggregate_report(self):
        row = dict(
            n=1000,
            exact=500,
            geometry=250,
            geometry3=400,
            complete=200,
            executable=950,
            returned=320,
            returned_geometry=225,
            returned_geometry3=300,
            returned_complete=190,
            wrong=95,
            changed=12,
            failed=4,
            tried=10,
            invalid=2,
            **{
                k + "_" + suffix: 0
                for k in ("exact", "complete", "geometry")
                for suffix in ("gained", "lost")
            },
        )
        stats = dict(dev=row, train=row, test=dict(row, n=2000))
        for p in ("test", "dev"):
            stats.update({p + "/" + b: row for b in report.study.BINS})
        for p, names in report.GROUPS.items():
            stats[p] = dict(row, n=264)
            stats.update({p + "/" + k: row for k in names})
        choice = dict(arm="A8", count=96000, presentations=600000, merged=True)
        stages = {key: stats for key in report.STAGES}
        final = {s: stages for s in report.SEEDS}
        output = "\n\n".join(report.report(choice, {"dev": stats}, stages, final, True, 400))
        self.assertEqual(output.count("<details>"), 1)
        self.assertEqual(output.count("</details>"), 1)
        self.assertIn("Merged then searched", output)
        self.assertIn("G6 absolute raw gap", output)
        self.assertLess(len(output.splitlines()), 190)
