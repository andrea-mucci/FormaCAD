from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import organic37_benchmark, topology38 as t, topology38_benchmark


def plate():
    p = np.zeros((32,) * 3)
    p[10:22, 4:28, 4:28] = 1
    p[:, 12:20, 12:20] = 0
    return p


def archive(path, p):
    np.savez(
        path,
        probability_zxy=p,
        center_mm=[0, 0, 0],
        span_mm=[32, 32, 32],
        available_xyz=[False, False, True],
        weights_sha256="a" * 64,
        advisory_only=True,
    )


class TopologyTests(unittest.TestCase):
    def test_limited_cleanup(self):
        p = plate()
        p[1, 1, 1] = 0.51
        p[15, 8, 8] = 0.49
        out, changes = t.cleanup(p)
        np.testing.assert_array_equal(out, plate())
        self.assertEqual(changes, dict(islands=1, bubbles=1))
        self.assertEqual(p[1, 1, 1], 0.51)
        for site, value in [((1, 1, 1), 1), ((15, 8, 8), 0), ((slice(3),) * 3, 1)]:
            bad = p.copy()
            bad[site] = value
            with self.assertRaises(ValueError):
                t.cleanup(bad)
        p[:6] = 0.51
        with self.assertRaisesRegex(ValueError, "substantial"):
            t.cleanup(p)

    def test_core_protection(self):
        p = plate()
        protected = t.guards(p)
        self.assertGreater(protected[2][0], 0)
        self.assertEqual(t.agreement(p > 0.5, p, protected), 1)
        for site in [(16, 16, 16), (16, 8, 8)]:
            changed = p > 0.5
            changed[site] ^= True
            with self.assertRaises(ValueError):
                t.agreement(changed, p, protected)

    def test_checked_edit_and_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "field.npz"
            output = Path(tmp) / "proposal"
            archive(source, plate())
            result = t.convert(source, output, 192)
            self.assertTrue(result["review_required"])
            self.assertEqual(result["predicted_tunnels"], 1)
            self.assertTrue(organic37_benchmark.exercise(output)["passed"])
            with self.assertRaises(ValueError):
                t.convert(source, output)
            other = output.with_name("other")
            refused = t.convert(source, other, tunnels=0)
            self.assertIsNone(refused["candidate"])
            self.assertEqual(list(other.iterdir()), [other / "decision.json"])

    def test_abstain_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "field.npz"
            output = Path(tmp) / "proposal"
            archive(source, plate() * np.nan)
            with self.assertRaises(ValueError):
                t.convert(source, output)
            self.assertFalse(output.exists())
            p = plate()
            p[1, 1, 1] = 1
            archive(source, p)
            with self.assertRaises(ValueError):
                t.convert(source, output, tunnels=True)
            result = t.convert(source, output)
            self.assertIsNone(result["candidate"])
            self.assertIn("disconnected", result["reason"])
            self.assertFalse((output / "part.step").exists())

    def test_bind_fields_by_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fields = [root / "case-000", root / "case-001"]
            for d, key in zip(fields, ["b", "a"], strict=True):
                d.mkdir()
                (d / "mesh.txt").write_text(key)
            items = [({}, "a"), ({}, "b")]
            with patch.object(topology38_benchmark.grid28, "cohort", return_value=items):
                jobs = list(topology38_benchmark.sources(root, root))
                self.assertEqual([item[1] for _, item in jobs], ["b", "a"])
                (fields[1] / "mesh.txt").write_text("b")
                with self.assertRaisesRegex(ValueError, "repeated"):
                    list(topology38_benchmark.sources(root, root))

    def test_paired_denominator(self):
        no = dict(score=None)
        yes = dict(score=dict(iou=0.8, same_genus=True), edit=dict(passed=True))
        stats = topology38_benchmark.summarize(
            [dict(prior=yes, multiscale=no), dict(prior=yes, multiscale=yes)]
        )
        self.assertEqual(stats["lost_returns"], 1)
        self.assertEqual(stats["paired"], 1)
        self.assertEqual(stats["multiscale"]["mean_all"], 0.4)
        self.assertEqual(stats["multiscale"]["edits"], 1)
