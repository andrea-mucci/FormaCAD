from pathlib import Path
import runpy
import unittest

from cadbench import corpus

ROOT = Path(__file__).resolve().parents[1]


class PilotReportTests(unittest.TestCase):
    def test_new_project_is_disjoint(self):
        rows = corpus.read_rows(ROOT / "results/phase1-pilot/tk.jsonl")
        previous = corpus.read_rows(
            ROOT / "results/phase1-community/evaluation.jsonl"
        ) + corpus.read_rows(ROOT / "results/sources/inventory.jsonl")
        self.assertEqual(len(rows), 39)
        self.assertEqual(len({r["sha256"] for r in rows} - {r["sha256"] for r in previous}), 39)
        tree = dict(
            sha=corpus.TK_REV,
            tree=[
                dict(type="blob", mode="100644", path=r["path"], size=r["bytes"], sha=r["git_blob"])
                for r in reversed(rows)
            ],
        )
        sample = corpus.printer_sample(tree, corpus.TK_REPO, corpus.TK_REV, "unreviewed")
        self.assertEqual(
            [dict(r, sha256=h["sha256"]) for r, h in zip(sample, rows, strict=True)], rows
        )

    def test_changed_controls_never_count_as_repaired(self):
        compare = runpy.run_path(str(ROOT / "scripts/pilot-report.py"))["compare"]

        def evidence(name, passed):
            trials = [dict(set={name: x}, passed=passed, reason="finish") for x in (9.5, 10.5)]
            return dict(
                records=[dict(path="a", sha256="hash", trials=trials)],
                attempts=2,
                passed=2 * int(passed),
                both_passed=int(passed),
            )

        row = dict(
            path="a",
            sha256="hash",
            result="B",
            previous_match=True,
            snapshot_verified=False,
            rights_review="manual",
        )
        same = compare([row.copy()], evidence("depth", False), evidence("depth", True))
        other = compare([row.copy()], evidence("depth", False), evidence("width", True))
        self.assertEqual(same["now_both_pass"], 1)
        self.assertEqual(other["now_both_pass"], 0)
        self.assertEqual(other["unpaired"], ["a"])
