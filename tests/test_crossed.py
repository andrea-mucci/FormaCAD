"""Public regression checks for the paired family and acquisition experiment."""

import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cadquery as cq
import numpy as np

from formacad.eval import crossed
from formacad.eval.bench_v1 import sensor
from formacad.kernel import section_loft


class CrossedTests(unittest.TestCase):
    def test_fixed_balanced_cases(self):
        cases = list(crossed.cases())
        self.assertEqual(len(cases), 24)
        raw = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "7b8fe310567640ab093bd8bf5c169f961256adc895ab12bfa2832375f8b9e226",
        )
        self.assertEqual(
            {(b, f) for b, f, _ in cases}, {(b, f) for b in range(6) for f in crossed.FAMILIES}
        )

    def test_sensor_pairs_share_draws_and_camera(self):
        tri = section_loft.tessellate(cq.Workplane("XY").box(21, 24, 16).val())
        pair = crossed.paired_observations(tri, 2)
        clean, shift = pair["clean"], pair["perturbed"]
        replay = crossed.paired_observations(tri, 2)
        for name in crossed.CONDITIONS:
            for k, v in pair[name].items():
                np.testing.assert_array_equal(replay[name][k], v)
        rotation, offset = sensor.pose(np.random.default_rng([crossed.SEED, 2]))
        np.testing.assert_allclose(clean["points_mm"] @ rotation.T + offset, shift["points_mm"])
        cosine = np.sum((clean["normals"] @ rotation.T) * shift["normals"], axis=1)
        np.testing.assert_allclose(np.rad2deg(np.arccos(cosine)), 2)
        for k in ("center_mm", "pitch_mm"):
            np.testing.assert_array_equal(clean[k], shift[k])
        self.assertTrue(np.all(shift["depth_mm"][~shift["mask"]] == 0))
        self.assertFalse(np.array_equal(clean["mask"], shift["mask"]))

    def test_same_occt_reference_scored_twice(self):
        case = next(crossed.cases())
        with patch.object(
            crossed.evaluate, "estimates", return_value={"median": case[2]}
        ) as estimates:
            block, family, paired = crossed.one((case, None, None, True))
        self.assertEqual((block, family), (0, "fluted"))
        self.assertEqual(estimates.call_count, 2)
        for condition in crossed.CONDITIONS:
            row = paired[condition]["median"]
            self.assertTrue(row["passed"])
            np.testing.assert_allclose(row["errors"], 0, atol=1e-6)

    def test_gate_and_private_destination(self):
        with self.assertRaises(ValueError):
            crossed.one((None, None, None, False))
        with self.assertRaises(ValueError):
            crossed.run(None, None, None, 1, False)
        with self.assertRaises(ValueError):
            crossed.run(None, None, Path(crossed.__file__).with_name("output.json"), 1, True)

    def test_paired_effects_and_failures(self):
        valid = dict(
            errors=[0.0, 0.0, 0.0],
            confidence=0.1,
            topology=True,
            layout=True,
            passed=True,
            iou48=1.0,
        )
        rows = [
            (
                b,
                f,
                dict(
                    clean={"network": valid}, perturbed={} if f == "fluted" else {"network": valid}
                ),
            )
            for b, f, _ in crossed.cases()
        ]
        report = crossed.summarize(rows)
        self.assertTrue(report["allow_legacy_priors"])
        text = crossed.tables(report)
        for label in crossed.report.LABELS:
            self.assertEqual(text.count(label), 6)
        self.assertEqual(report["attempts_per_rung"], 48)
        effects = report["effects"]["network"]["passed"]
        self.assertEqual(effects["fluted_sensor"]["mean"], -1.0)
        self.assertEqual(effects["independent_sensor"]["mean"], 0.0)
        self.assertEqual(effects["interaction"], dict(mean=1.0, low=1.0, high=1.0))
        cell = report["cells"]["fluted"]["perturbed"]
        self.assertEqual(tuple(cell), crossed.baselines.RUNGS)
        self.assertEqual(cell["network"]["failures"], 6)
        self.assertIsNone(cell["network"]["measured_mae_mm"])
        self.assertEqual(report["cells"]["independent"]["clean"]["network"]["attempts"], 18)
        for bad in (rows[1:], rows + [rows[0]], rows[:-1] + [(5, "enclosure", {"clean": {}})]):
            with self.assertRaises(ValueError):
                crossed.summarize(bad)
