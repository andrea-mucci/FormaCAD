"""Contracts for fresh-scan evaluation, exact geometry and one-shot arm selection."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from formacad.eval import readability as metrics
from formacad.kernel import deadline
from scripts import check_readability as check, report_readability as report


def views():
    result = dict(center_mm=np.zeros(3), pitch_mm=np.asarray(1.0))
    for prefix in ("", "negative_"):
        result[prefix + "depth_mm"] = np.zeros((3, 128, 128))
        result[prefix + "mask"] = np.ones((3, 128, 128), bool)
    return result


def compare_codes():
    code = [["box", 80, 60, 30], ["through", "top", 11, 4, 12], ["move", 1, 2, 3]]
    opposite = deepcopy(code)
    opposite[1][1] = "bottom"
    target = metrics.reference(check.program.triangles(code))
    shifted = deepcopy(code)
    shifted[-1][1] += 2
    return [
        metrics.grade(t, c, target_view=target)
        for t, c in ((code, opposite), (code, shifted), (None, code), (code, None))
    ]


def comparison(one=100, multi=100, gap=0):
    dev = [200, one, multi, 0]
    train = [200, one, multi, gap]
    result = {}
    for panel, counts in (("dev", dev), ("train", train)):
        result[panel] = dict(n=1000, e_exact=sum(counts))
        for k, n in zip(metrics.BINS, counts, strict=True):
            result[panel + "/" + k] = dict(n=250, e_exact=n)
    return result


class Readability(unittest.TestCase):
    def test_sliding_depth_and_support(self):
        target = views()
        draft = deepcopy(target)
        # Straddles a non-overlapping tile boundary. Absolute signed errors cannot cancel.
        draft["negative_depth_mm"][2, 2, 2:4] = [4, -5]
        self.assertTrue(metrics.geometry_right(target, draft))
        draft["negative_depth_mm"][2, 2, 3] = -5.01
        self.assertFalse(metrics.geometry_right(target, draft))
        draft = deepcopy(target)
        draft["mask"][0, -1, -1] = False
        self.assertFalse(metrics.geometry_right(target, draft))
        draft = deepcopy(target)
        draft["pitch_mm"] = np.asarray(2)
        with self.assertRaises(ValueError):
            metrics.geometry_right(target, draft)

    def test_partial_window_divides_by_hits(self):
        target = views()
        target["mask"][1, :3, :3] = False
        target["mask"][1, 0, 0] = True
        draft = deepcopy(target)
        draft["depth_mm"][1, 0, 0] = 1.01
        self.assertFalse(metrics.geometry_right(target, draft))

    def test_canonical_typed_and_independent_geometry(self):
        equal, shifted, untyped, failed = deadline.bounded(120, compare_codes)
        self.assertEqual(equal, dict.fromkeys(metrics.empty(), 1))
        self.assertEqual(shifted, dict(executable=1, exact=1, geometry=0, complete=0))
        self.assertEqual(untyped, dict(executable=1, exact=0, geometry=1, complete=0))
        self.assertEqual(failed, metrics.empty())

    def test_panels_and_audit_shapes(self):
        self.assertEqual(len(set(check.panel_names("dev"))), 2000)
        self.assertEqual(len(set(check.panel_names("test"))), 3376)
        self.assertFalse(set(check.panel_names("dev")) & set(check.panel_names("test")))
        self.assertEqual(check.START["dev"], 5000000)
        self.assertEqual(check.START["test"], 6000000)
        # A long-lived test runner can already own native OCCT worker pools.
        # Start from the same clean interpreter boundary as panel preparation.
        command = """
import json
from formacad.kernel.deadline import bounded
from scripts.check_readability import extra
print(json.dumps([len(bounded(90, extra, 24*i)) for i in range(11)]))
"""
        import json

        counts = json.loads(subprocess.check_output([sys.executable, "-c", command], timeout=180))
        self.assertEqual(len(counts), 11)
        self.assertTrue(all(n > 0 for n in counts))

    def test_strict_gap_inclusive_tie_and_comparator_order(self):
        result = metrics.select(dict(A=comparison(gap=150), B=comparison(multi=115)))
        self.assertEqual((result["winner"], result["count"]), ("A", 96000))
        result = metrics.select(dict(A=comparison(gap=151), B=comparison(one=101, multi=85)))
        self.assertEqual((result["winner"], result["count"]), ("B", 192000))
        result = metrics.select(
            dict(
                A=comparison(one=200),
                B=comparison(multi=116),
                C6=comparison(multi=116),
                C12=comparison(one=125, multi=115),
            )
        )
        self.assertEqual(result["winner"], "C12")
        self.assertFalse(result["probe"])
        with self.assertRaises(ValueError):
            metrics.select(dict(A=comparison()))

    def test_scope_and_nonempty_intersections(self):
        code = [["through", "top", 0, 0, 12], ["circular", 3]]
        self.assertEqual(set(metrics.scopes(code)), {"axial", "round", "axial+round"})
        self.assertEqual(metrics.scopes([]), [])
        stats = comparison()
        stats["scope/axial/1"] = dict(n=100, e_exact=70)
        stats["scope/round/1"] = dict(n=125, e_exact=87)
        stats["scope/axial+round/1"] = dict(n=50, e_exact=48)
        result = metrics.select(dict(A=stats, B=comparison()))
        self.assertTrue(result["probe"])
        self.assertEqual(result["proposed"], "axial")

    def test_denominators_refusals_and_wrong_returns(self):
        row = dict(
            camera="a",
            panel="test",
            group="",
            cuts=2,
            typed=True,
            scores=dict(e=metrics.empty(), f=metrics.empty()),
            fit=dict(accepted=False),
        )
        other = deepcopy(row)
        other.update(camera="b", fit=dict(accepted=True))
        other["scores"]["e"]["exact"] = 1
        other["scores"]["f"]["complete"] = 1
        totals = metrics.summarize([row, other])
        self.assertEqual(totals["test"], totals["test/2"])
        self.assertEqual(
            [totals["test"][k] for k in ("n", "returned", "wrong", "recovered")], [2, 1, 1, 1]
        )
        with self.assertRaises(ValueError):
            metrics.summarize([row, row])
        self.assertAlmostEqual(metrics.wilson(0, 24)[1], 0.1379762, places=6)
        self.assertIsNone(metrics.wilson(0, 0))
        self.assertIn("undefined", report.interval(0, 0))

    def test_locked_test_and_interrupted_predictions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                check.score(root, "test", 1, "A", 96000, 5701)
            path = root / "case.json"
            with patch.object(check.deadline, "bounded", return_value=[["box", 1, 2, 3]]) as mock:
                result = check.prediction(path, "sha", {})
                self.assertEqual(result, check.prediction(path, "sha", {}))
                mock.assert_called_once()
                path.with_suffix(".draft").unlink()
                self.assertEqual(check.prediction(path, "sha", {})["failure"], "interrupted")
                mock.assert_called_once()
            check.freeze(path, dict(value=1))
            with self.assertRaises(ValueError):
                check.freeze(path, dict(value=2))

    def test_report_and_thresholds_retain_denominators(self):
        # Exercise every report branch, including classes with a single populated bin,
        # empty returns, untyped controls and two recurrent pass counts.
        from formacad.data import programs

        def synthetic(split):
            for label, i in check.plan(split):
                group = ""
                if label == "held":
                    group = programs.HOLDOUTS[i % 5]
                if label in ("audit", "extra"):
                    group = (check.AUDIT if label == "audit" else check.A6)[i // 24]
                for panel, key, _ in check.keys(label, i):
                    fit = {} if split == "dev" else {"fit": dict(accepted=False)}
                    yield dict(
                        panel=panel,
                        group=group,
                        camera=key,
                        cuts=i % 4 if not group else 1,
                        typed=label != "extra",
                        scopes=["round"],
                        scores={
                            arm: metrics.empty()
                            for arm in ("abcde" if split == "dev" else "abcdef")
                        },
                        **fit,
                    )

        stats = {split: metrics.summarize(synthetic(split)) for split in ("dev", "test")}
        chosen = dict(winner="A", count=96000, with_c=True, probe=True, proposed=None)
        with (
            patch.object(check, "locked", return_value=chosen),
            patch.object(check, "verified", side_effect=lambda root, name, split: stats[split]),
        ):
            text = report.report(None)
        self.assertIn("No tested restriction qualifies", text)
        self.assertIn("0/24 [0.0, 13.8]", text)
        self.assertIn("n/a / 0 / n/a", text)
        self.assertIn("0/0 miss", text)
        self.assertIn("C12 96k", text)
        self.assertEqual(text.count("| a · fixed |"), text.count("| f · after solver |"))

    def test_import_only_accepts_matching_development_evidence(self):
        from scripts import import_development as intake

        truth = [["box", 80, 60, 30], ["move", 1, 2, 3]]
        meta = dict(panel="dev", truth=truth, camera="capture")
        score = dict.fromkeys(metrics.empty(), 1)
        row = dict(
            panel="dev", camera="capture", sha="digest", drafts={"e": truth}, scores={"e": score}
        )
        draft = dict(sha="digest", raw=truth)
        intake.validate(meta, "digest", row, draft, "digest")
        for changed, new_row in (
            (dict(meta, panel="test"), dict(row, panel="test")),
            (meta, dict(row, camera="other")),
            (meta, dict(row, scores={"e": dict(score, exact=0, complete=0)})),
            (meta, dict(row, scores={"e": dict(score, geometry=2)})),
        ):
            with self.assertRaises(ValueError):
                intake.validate(changed, "digest", new_row, draft, "digest")
        with self.assertRaises(ValueError):
            intake.validate(meta, "digest", row, draft, "wrong")
        with self.assertRaises(ValueError):
            intake.source("../outside.py")
        self.assertTrue(intake.near([1.0], [1.0001]))
        self.assertFalse(intake.near([1.0], [1.01]))

    def test_reserved_confirmation_never_reissues_and_missing_is_failure(self):
        from scripts import import_confirmation as intake

        meta = dict(panel="test", truth=None, typed=False)
        row, draft = intake.lost(meta, "sha")
        intake.validate(meta, "sha", row, draft)
        self.assertEqual(row["scores"]["f"], metrics.empty())
        self.assertFalse(row["fit"]["accepted"])
        with self.assertRaises(ValueError):
            intake.validate(
                meta, "sha", dict(row, fit=dict(accepted=True, fit_accepted=False)), draft
            )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "eval").mkdir()
            info = ("arm", dict(count=96000), dict(key="sha"), dict(receipt="token"))
            with (
                patch.object(intake, "details", return_value=info),
                patch.object(check, "check_split"),
            ):
                self.assertEqual(intake.reserve(root, 5701), "token")
                with self.assertRaises((ValueError, FileExistsError)):
                    intake.reserve(root, 5701)
                dest = root / "eval" / "arm" / "test"
                self.assertEqual((dest / "key.claim").read_text(), "sha")
                self.assertFalse(intake.copy_case(root, dest, root, "key", "sha", False))
                with patch.object(check, "read", return_value=(meta, None, None)):
                    self.assertTrue(intake.copy_case(root, dest, root, "key", "sha", True))
                self.assertEqual(check.read_unique(dest / "key.json"), row)

    def test_confirmation_rejects_ungated_changes(self):
        from scripts import import_confirmation as intake

        raw = [["box", 80, 60, 30], ["move", 1, 2, 3]]
        final = deepcopy(raw)
        final[0][1] += 0.5
        meta = dict(panel="test", truth=raw)
        score = dict.fromkeys(metrics.empty(), 1)
        fit = dict(
            accepted=True,
            fit_accepted=True,
            initial=2,
            initial_mean=1,
            pose_only=1,
            pose_only_mean=1,
            trial=0.5,
            trial_mean=0.5,
            final=0.5,
            final_mean=0.5,
        )
        row = dict(
            panel="test",
            sha="sha",
            drafts=dict(e=raw, f=final),
            scores=dict(e=score, f=score),
            fit=fit,
        )
        draft = dict(sha="sha", raw=raw)
        intake.validate(meta, "sha", row, draft)
        fit["pose_only"] = 0.5
        with self.assertRaises(ValueError):
            intake.validate(meta, "sha", row, draft)

    def test_control_retrieval_must_preserve_source_and_relative_placement(self):
        from scripts import import_controls as intake

        poses = {intake.fingerprint(check.study.FIXED): (np.zeros(3), np.zeros((2, 3)))}
        obs = views()
        meta = dict(panel="dev", truth=check.study.FIXED)
        drafts = dict(
            a=check.study.FIXED, b=check.study.FIXED, c=deepcopy(check.study.FIXED), d=None
        )
        row = dict(
            panel="dev", sha="sha", drafts=drafts, scores={k: metrics.empty() for k in "abcd"}
        )
        with patch.object(check.study, "box", return_value=check.study.FIXED):
            intake.validate(meta, obs, "sha", row, poses)
            drafts["c"][-1][1] += 1
            with self.assertRaises(ValueError):
                intake.validate(meta, obs, "sha", row, poses)
