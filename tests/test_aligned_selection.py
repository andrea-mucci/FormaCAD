"""Private development decision locks and replay integrity."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import select_aligned as select


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def stats(exact, rescan, one=150, tiny=20):
    values = {}
    for p, n in (("dev", exact), ("train", rescan)):
        values[p] = {"n": 1000, "exact": n, "type_n": 250, "<8_n": 50, "<8": tiny}
        for k in select.study.BINS:
            values[p + "/" + k] = dict(n=250, exact=one if k == "1" else 0)
    return values


def evidence(root, name, policy=None):
    arm, n, total, seed = name.split("-")
    assert seed == "5900"
    if total == "600000":
        summary = stats(444, 460, tiny=23 if arm == "P2" else 22)
    elif total == "4800000":
        summary = stats(530, 600)
    elif n == "96000":
        summary = stats(491, 610)
    else:
        summary = stats(500, 549)
    tail = dict(weights=[1, 1], sums=[1.0, 0.9], means=[1.0, 0.9], decline_fraction=1 - 0.9)
    report = dict(steps=20, tail_loss=tail, seconds=50.0)
    audit = dict(label=name, exact=summary["dev"]["exact"], rescan=summary["train"]["exact"])
    rows = [dict(panel=p) for p in ("train", "dev") for _ in range(1000)]
    return summary, report, audit, rows


class Selection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(
            patch.object(
                select,
                "verified",
                side_effect=lambda root, task: select.read_unique(
                    root / "local-controls" / task / "summary.json"
                ),
            )
        )
        write(
            self.root / "local-controls/rim/summary.json",
            dict(n=500, fully_evaluated=500, rims=550),
        )
        write(
            self.root / "local-controls/add/summary.json",
            dict(n=500, fully_evaluated=500, restored=15, spurious=3, enable=False),
        )

    def test_schedule_pending_then_extension_and_frozen_development_only_tuning(self):
        with (
            patch.object(select, "evidence", side_effect=evidence),
            patch.object(select.local_search, "tune", return_value=dict(m1=0.15, m2=0.25)) as tune,
        ):
            self.assertEqual(select.run(self.root, "winner"), "P2")
            config = json.loads(select.run(self.root, "schedule"))
            self.assertTrue(config["needs_extension"])
            self.assertEqual(config["initial_policy"], dict(rims=True, add=False))
            with self.assertRaises(ValueError):
                select.run(self.root, "select")
            self.assertFalse((self.root / "selection.json").exists())
            name = select.label("P2", 192000, 4800000)
            write(select.folder(self.root, name) / "dev.summary", {})
            with self.assertRaises(ValueError):
                select.run(self.root, "select", drop_extension=True)
            selected = json.loads(select.run(self.root, "select"))
            self.assertEqual(selected["presentations"], 4800000)
            self.assertFalse(selected["needs_extension"])
            self.assertEqual(selected["policy"], dict(rims=True, add=False, m1=0.15, m2=0.25))
            rows = tune.call_args.args[0]
            self.assertEqual(len(rows), 1000)
            self.assertEqual({r["panel"] for r in rows}, {"dev"})
            tune.return_value = dict(m1=0.1, m2=0.2)
            with self.assertRaises(ValueError):
                select.run(self.root, "select")

    def test_budget_omissions_and_prevent_posthoc_drop(self):
        with (
            patch.object(select, "evidence", side_effect=evidence),
            patch.object(select.local_search, "tune", return_value=dict(m1=0.1, m2=0.2)),
        ):
            select.run(self.root, "select", drop_p3=True)
            frozen = select.read_unique(self.root / "selection.json")
            self.assertEqual(frozen["presentations"], 2400000)
            self.assertEqual(frozen["audit"]["rule3"]["status"], "budget omission")
            self.assertTrue(frozen["audit"]["rule1"]["drop_p3"])
            name = select.label("P3", 96000, 600000)
            write(select.folder(self.root, name) / "dev.summary", {})
            with self.assertRaises(ValueError):
                select.run(self.root, "winner", drop_p3=True)

    def test_oracle_strict_gate_and_exact_tail(self):
        write(
            self.root / "local-controls/add/summary.json",
            dict(n=500, fully_evaluated=500, restored=15, spurious=3, enable=True),
        )
        with self.assertRaises(ValueError):
            select.oracle_policy(self.root)
        report = evidence(self.root, select.label("P2", 192000, 2400000))[1]
        self.assertAlmostEqual(select.fall(report), 0.1)
        report["tail_loss"]["decline_fraction"] = 0.01
        with self.assertRaises(ValueError):
            select.fall(report)

    def test_receipt_recounts_rows_and_rejects_changed_claim_or_summary(self):
        root = self.root
        name = select.label("P2", 96000, 600000)
        folder = select.folder(root, name)
        base = folder.parent
        model = root / "models" / (name + ".json")
        write(
            model,
            dict(
                arm="P2",
                programs=96000,
                examples=600000,
                seed=5900,
                parameters=5765111,
                peak_reserved_bytes=1000000,
                ledger=100,
                seconds=90,
                batch_size=64,
                steps=9375,
                sha256="training",
                schedule="warmup-cosine-zero",
            ),
        )
        model.with_suffix(".pt").write_bytes(b"fixture")
        seal = {"dev-0000": "sealed"}
        write(root / "dev.json", seal)
        with (
            patch.object(
                select, "read_capture", return_value=({"panel": "dev", "cuts": 1}, None, None)
            ),
            patch.object(select.check_aligned, "sources", return_value="source"),
            patch.object(select.check_detail, "train_digest", return_value="training"),
            patch.object(select.aligned_panel, "plan", return_value=[("dev", 0)]),
            patch.object(select.study, "development"),
        ):
            receipt = select.check_aligned.receipt(root, name, "dev", {}, seal)
            write(root / "reservations" / (name + "-" + select.binding({}) + ".json"), receipt)
            del receipt["policy"]
            write(base / "dev.binding", receipt)
            draft = dict(sha="sealed")
            write(base / "dev-0000.draft", draft)
            claim = base / "dev-0000.claim"
            claim.write_text("sealed")
            raw = dict(exact=1, features={"<8_n": 1})
            row = dict(panel="dev", cuts=1, sha="sealed", draft=draft, pass2=raw, raw=raw)
            write(folder / "dev-0000.json", row)
            summary = dict(raw=select.study.aggregate([row], "raw"))
            summary["raw"]["train"] = dict(exact=0)
            # Supply a tiny synthetic re-scan panel to the tally fixture.
            original = select.study.aggregate
            with patch.object(
                select.study,
                "aggregate",
                side_effect=lambda rows, k: dict(original(rows, k), train=dict(exact=0)),
            ):
                write(folder / "dev.summary", summary)
                self.assertEqual(select.evidence(root, name)[2]["exact"], 1)
                with (
                    patch.object(select.check_aligned, "sources", return_value="changed"),
                    self.assertRaises(ValueError),
                ):
                    select.evidence(root, name)
                write(folder / "dev-0000.json", dict(row, fit={"comparisons": []}))
                with self.assertRaises(ValueError):
                    select.evidence(root, name)
                write(folder / "dev-0000.json", row)
                claim.write_text("changed")
                with self.assertRaises(ValueError):
                    select.evidence(root, name)
                claim.write_text("sealed")
                summary["raw"]["dev"]["exact"] = 0
                write(folder / "dev.summary", summary)
                with self.assertRaises(ValueError):
                    select.evidence(root, name)
