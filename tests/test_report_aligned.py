"""Aggregate report contracts, independent of any trained model."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import report_aligned as report


class Report(unittest.TestCase):
    def test_paired_diagnostics_count_multiple_edits_once_per_design(self):
        truth = [["box", 80, 60, 30], ["yaw", 5], ["move", 0, 0, 0]]
        raw = [["box", 80, 63, 30], ["yaw", 7], truth[-1]]
        fitted = [truth[0], raw[1], truth[-1]]

        def case(actions, before, after):
            return dict(
                panel="test",
                truth=truth,
                draft=dict(passes=[truth, raw]),
                raw=dict(exact=1),
                continuous=dict(exact=before),
                final=dict(exact=after),
                fit=dict(continuous=fitted, actions=[dict(action=a) for a in actions]),
            )

        values = report.diagnostics(
            [
                case(["rim"], 1, 0),
                case(["rim", "sibling", "sibling"], 0, 1),
                dict(panel="test", fit={}, raw={}, continuous={}, final={}),
                dict(panel="held"),
            ]
        )
        self.assertEqual(values["rim"], "2 · 1 (+0 / −1)")
        self.assertEqual(values["sibling"], "2 · 0 (+0 / −0)")
        self.assertEqual(values["multiple"], "1 (+1 / −0)")
        self.assertEqual(values["none"], "1 (+0 / −0)")
        self.assertEqual(values["Matched designs"], "1")
        self.assertEqual(values["yaw.angle"], "1 · 1 → 1 (+0 / −0)")
        self.assertEqual(values["box.length"], "1 · 1 → 0 (+1 / −0)")
        self.assertIn("box.length", "\n".join(report.diagnostic_tables({5901: values})))

    def test_coverage_figure_uses_all_nonempty_thresholds(self):
        import xml.etree.ElementTree as xml

        points = [
            dict(n=0, total=20),
            dict(n=4, total=20, complete=3),
            dict(n=7, total=20, complete=4),
        ]
        curves = {
            seed: {"test": {"continuous": points, "final": points[:1]}}
            for seed in report.study.SEEDS
        }
        root = xml.fromstring(report.coverage_svg(curves))
        self.assertEqual(len(root.findall("{*}circle")), len(curves))
        lines = [p.attrib["d"] for p in root.findall("{*}path") if p.get("fill") == "none"]
        self.assertEqual(len(lines), len(curves))
        self.assertTrue(all("H" in line and "V" in line for line in lines))

    def test_replay_rejects_modified_metadata_and_kernel_counts(self):
        score = dict(features={})
        row = dict(
            truth=None,
            sha="seal",
            draft={},
            fit={},
            code=None,
            pass1=score,
            pass2=score,
            continuous=score,
            final=score,
        )
        with (
            patch.object(report.panel, "plan", return_value=[("test", 0)]),
            patch.object(report.old, "read", return_value=({"truth": None}, {"pitch_mm": 1}, None)),
            patch.object(report.detail_study, "features", return_value={}),
        ):

            def check():
                return report.replay_panel(None, "test", [row])

            self.assertEqual(check(), (1, 1))
            row["truth"] = []
            with self.assertRaises(ValueError):
                check()
            row["truth"] = None
            score["exact"] = 1
            with self.assertRaises(ValueError):
                check()

    def test_scopes_never_claim_typed_scores(self):
        row = dict(
            complete=7, geometry_v3=3, returned=2, returned_complete=7, returned_geometry_v3=1
        )
        stats = {k: dict(scope=row) for k in ("raw", "continuous", "final")}
        text = report.group_cell(stats, "scope", False)
        self.assertNotIn("7", text)
        self.assertEqual(text.count("2→—/1"), 2)

    def test_curve_ties_zero_denominators_and_controls(self):
        points = [dict(n=0, total=20)]
        self.assertEqual(report.operating(points), report.DASH)
        points.append(dict(n=5, total=20, threshold=0.2, complete=2, geometry_v3=4))
        self.assertIn("5 (40.0%, 80.0%)", report.operating(points))
        row = dict(n=20, complete=1, returned=0, returned_complete=0, returned_geometry_v3=0)
        stats = {k: dict(test=row) for k in ("raw", "continuous", "final")}
        controls = {k: dict(n=2000, complete=13) for k in "abcd"}
        table = report.ladder({5901: stats}, controls)[-1]
        self.assertIn("0 / 0 / 13 / 0 / 0 / 0", table)
        self.assertEqual(
            [r.split("|")[1].strip()[0] for r in table.splitlines()[2:]], list("abcdef")
        )

    def test_repairs_are_distinct_and_failure_text_stays_private(self):
        row = dict(
            panel="test",
            raw={},
            continuous=dict(exact=1),
            final=dict(geometry_v3=1),
            fit=dict(raw_failure="private-name", repaired=True),
        )
        cells = report.changes(5901, [row])
        self.assertNotIn("private-name", str(cells))
        self.assertEqual(cells[1:3], ["1/1", 1])
        self.assertEqual(cells[-3:], ["+0 / −1", "+0 / −0", "+1 / −0"])

    def test_load_recounts_sealed_screen_and_rejects_tampering(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(report.panel, "plan", return_value=[("dev", 0)]),
        ):
            root = Path(tmp)
            name = "AR-96000-2400000-5900"
            base = root / "scores" / name
            seal = {"dev-0000": "sha"}
            binding = report.old.binding({})
            folder = base / ("screen-" + binding)
            folder.mkdir(parents=True)
            (root / "models").mkdir()
            (root / "reservations").mkdir()
            weights = root / "models" / (name + ".pt")
            weights.write_bytes(b"fixture")
            record = dict(
                label=name,
                split="dev",
                panel=report.old.binding(seal),
                weights=report.common.digest(weights),
            )
            draft = dict(sha="sha")
            row = dict(panel="dev", cuts=0, sha="sha", draft=draft, pass1={}, raw={})
            summary = {k: report.study.aggregate([row], k) for k in ("pass1", "raw")}
            write = report.common.write
            write(root / "dev.json", seal)
            write(root / "reservations" / (name + "-" + binding + ".json"), dict(record, policy={}))
            write(base / "dev.binding", record)
            write(base / "dev-0000.draft", draft)
            (base / "dev-0000.claim").write_text("sha")
            write(folder / "dev-0000.json", row)
            write(folder / "dev.summary", summary)
            args = (root, name, "dev", {}, ("screen",))
            self.assertEqual(report.load(*args)[0], summary)
            write(folder / "dev-0000.json", dict(row, raw=dict(exact=1), pass1=dict(exact=1)))
            with self.assertRaises(ValueError):
                report.load(*args)

    def test_supplemental_failures_remain_in_every_applicable_denominator(self):
        g = dict(
            fields={"depth": 500},
            limit_mm=1.5,
            counts={key: dict(two=1, three=1, v3=1) for key in report.calibrate_geometry.CASES},
        )
        rim = dict(n=503, fully_evaluated=500, failed=3, changed=1, rims=512)
        add = dict(
            n=502,
            fully_evaluated=500,
            failed=2,
            restored=6,
            spurious=1,
            enable=True,
            base=dict(enable=False),
        )
        dim = dict(n=501, fully_evaluated=500, failed=1, after=375)
        text = " ".join(report.calibration(g, rim, add, dim))
        for expected in ("1/512", "3/503", "6/502", "1/502", "enabled additions", "375/501"):
            self.assertIn(expected, text)
        with self.assertRaises(ValueError):
            report.calibration(g, rim, add, dict(dim, fully_evaluated=499))


class FreshControls(unittest.TestCase):
    def test_receipt_requires_complete_scan_set_and_bank(self):
        c = report.aligned_controls
        with patch.object(c, "COUNT", 1), patch.object(c, "source", return_value="source"):
            seal = {"test-0000": "capture"}
            self.assertNotEqual(c.ticket(seal, "bank"), c.ticket(seal, "other"))
            self.assertNotEqual(
                c.ticket(seal, "bank"), c.ticket({"test-0000": "different"}, "bank")
            )
            with self.assertRaises(ValueError):
                c.ticket({}, "bank")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                c.authorization(Path(tmp), True)

    def test_retrieval_both_poses_and_transfer(self):
        import json
        import numpy as np

        c = report.aligned_controls
        q = np.array([[1.0, 0.0], [0.0, 1.0]])
        best = np.full(2, np.inf)
        found = [None, None]
        views = dict(
            program=[json.dumps([["box", 20, 30, 40], ["move", 1, 2, 3]])] * 2,
            center_mm=np.array([[0, 1, 1], [1, 0, 1]]),
        )
        with patch.object(c.common, "describe", return_value=q[::-1]):
            c.update(q, [[0, 0, 0], [1, 1, 1]], best, found, views)
        self.assertEqual(found[0][-1], ["move", 0.0, 2.0, 2.0])
        self.assertEqual(found[1][-1], ["move", 2.0, 2.0, 3.0])

    def test_reject_typed_credit_without_executable_and_missing_attempts(self):
        c = report.aligned_controls
        drafts = dict.fromkeys("abcd")
        scores = {k: dict.fromkeys(c.FIELDS, 0) for k in drafts}
        row = dict(drafts=drafts, scores=scores, sha="ok")
        with patch.object(c, "fixed", return_value=dict(a=None, b=None)):
            c.validate(None, None, "ok", None, row)
            with self.assertRaises(ValueError):
                c.validate(None, None, "wrong", None, row)
            scores["c"]["complete"] = 1
            with self.assertRaises(ValueError):
                c.validate(None, None, "ok", None, row)
        with self.assertRaises(ValueError):
            c.summary([row], "ticket")

    def test_import_replays_and_detects_changes_before_publication(self):
        c = report.aligned_controls
        drafts = dict.fromkeys("abcd")
        scores = {k: dict.fromkeys(c.FIELDS, 0) for k in drafts}
        row = dict(drafts=drafts, scores=scores, sha="ok")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            incoming = root / "incoming"
            incoming.mkdir()
            seal = {"test-0000": "ok"}
            with (
                patch.object(c, "COUNT", 1),
                patch.object(c, "authorization", return_value=(seal, "token")),
                patch.object(c, "retrieve", return_value={"test-0000": None}),
                patch.object(c.panel, "read", return_value=({"truth": None}, None, None)),
                patch.object(c.common, "warm"),
                patch.object(c.common, "cool"),
                patch.object(c, "fixed", return_value=dict(a=None, b=None)),
                patch.object(c, "evaluate", return_value=dict(scores=scores)) as replay,
            ):
                c.common.write(incoming / "token.json", "token")
                c.common.write(incoming / "test-0000.json", row)
                c.common.write(incoming / "summary.json", c.summary([row], "token"))
                totals = c.ingest(root, incoming)
                replay.assert_called_once()
                self.assertEqual(totals, c.verified(root))
                c.common.write(root / "ladder" / "test-0000.json", dict(row, sha="changed"))
                with self.assertRaises(ValueError):
                    c.verified(root)
