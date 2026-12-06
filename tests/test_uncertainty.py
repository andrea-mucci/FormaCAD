import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from formacad.cli import measured_draft
from formacad.data import opposing
from formacad.inspect import uncertainty

PART = dict(
    solid="cylinder",
    through=True,
    width=45.0,
    length=45.0,
    height=18.0,
    diameter=13.0,
    depth=18.0,
    center=[4.0, -3.0, 11.0],
)
BIAS = dict(PART, width=46.0, length=46.0, center=[4.0, -3.0, 13.0])


class JointIntervals(unittest.TestCase):
    def test_rank_max_and_all_fields(self):
        # Five scale rows then ten scores. At 90% the largest score must be retained.
        rows = [(PART, BIAS)] * 5 + [(PART, PART)] * 9 + [(PART, BIAS)]
        calibration = uncertainty.calibrate(rows)
        self.assertEqual((calibration["rank"], calibration["quantile"]), (10, 1))
        result = uncertainty.assess(calibration, BIAS)
        self.assertTrue(uncertainty.covers(result, PART))
        self.assertFalse(uncertainty.covers(result, dict(PART, diameter=14.0)))
        self.assertEqual(result["ask_fields"], ["center_z", "width"])
        self.assertFalse(result["topology_calibrated"])
        self.assertEqual(result["decision"], "ask")
        corrected = uncertainty.assess(calibration, BIAS, {"center_z": 11.0, "length": 45.0})
        self.assertEqual(corrected["program"], PART)
        self.assertEqual(corrected["linked_from_supply"], ["width"])
        self.assertEqual(corrected["decision"], "review")
        self.assertFalse(corrected["approved"])

    def test_finite_rank_and_failed_attempts(self):
        for rows in ([(PART, PART)] * 6, [(PART, PART)] * 14 + [(PART, None)]):
            calibration = uncertainty.calibrate(rows)
            self.assertIsNone(calibration["quantile"])
            json.dumps(calibration, allow_nan=False)
            for prediction in (PART, None):
                result = uncertainty.assess(calibration, prediction)
                self.assertFalse(uncertainty.covers(result, PART))
                self.assertEqual(result["decision"], "ask")
                self.assertTrue(result["questions"])
            with self.assertRaises(ValueError):
                uncertainty.assess(calibration, None, {"width": 46.0})

    def test_invalid_replies_and_calibration(self):
        calibration = uncertainty.calibrate([(PART, BIAS)] * 30)
        for supplied in (
            {"diameter": 90.0},
            {"width": 40.0, "length": 41.0},
            {"through": False},
            {"depth": False},
            {"center_x": float("nan")},
            {"height": -1},
        ):
            with self.assertRaises(ValueError):
                uncertainty.assess(calibration, PART, supplied)
        for bad in (dict(rank=1), dict(quantile=-1), dict(coverage=2), dict(scales={})):
            with self.assertRaises(ValueError):
                uncertainty.assess({**calibration, **bad}, PART)

    def test_private_cli_requires_matching_camera_and_topology(self):
        front, both = opposing.capture(PART, 45)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, calibration, reply = (
                root / name for name in ("rays.npz", "cal.json", "reply.json")
            )
            calibration.write_text(
                json.dumps(dict(views=6, calibration=uncertainty.calibrate([(PART, BIAS)] * 30)))
            )
            np.savez(source, **front)
            with self.assertRaises(ValueError):
                measured_draft.run(source, calibration, root / "wrong")
            np.savez(source, **both)
            first = measured_draft.run(source, calibration, root / "first")
            self.assertEqual(first["decision"], "ask")
            self.assertFalse((root / "first/draft").exists())
            answer = dict(
                solid="cylinder", through=True, measurements_mm={"center_z": 11.0, "width": 45.0}
            )
            for invalid in (dict(answer, through=1), dict(answer, solid="box")):
                reply.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    measured_draft.run(source, calibration, root / "invalid", reply)
            reply.write_text(json.dumps(answer))
            result = measured_draft.run(source, calibration, root / "second", reply)
            self.assertEqual(result["stage"], "with supplied measurements")
            self.assertTrue(result["review_required"])
            self.assertTrue(result["step_round_trip_checked"])
            self.assertTrue((root / "second/draft/part.step").is_file())
            with patch.object(measured_draft, "predict_solver", side_effect=ValueError):
                result = measured_draft.run(source, calibration, root / "failed")
                self.assertEqual(result["decision"], "ask")
                self.assertFalse(result["step_round_trip_checked"])

    def test_local_frame_discards_pose_only_after_explicit_choice(self):
        bias = dict(PART, center=[7.0, -3.0, 11.0])
        calibration = uncertainty.calibrate([(PART, bias)] * 30)
        original = uncertainty.assess(calibration, bias)
        local = uncertainty.local_frame(original)
        self.assertEqual(original["ask_fields"], ["center_x"])
        self.assertEqual(local["decision"], "review")
        self.assertEqual(local["program"]["center"], [0, 0, 0])
        self.assertEqual(original["program"], bias)
        self.assertIsNone(local["intervals_mm"]["center_x"])
        with self.assertRaises(ValueError):
            uncertainty.local_frame(uncertainty.assess(calibration, bias, {"center_y": 1.0}))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "capture.npz", **opposing.capture(PART, 45)[1])
            (root / "cal.json").write_text(json.dumps(dict(views=6, calibration=calibration)))
            (root / "reply.json").write_text(
                json.dumps(dict(solid="cylinder", through=True, measurements_mm={}))
            )
            args = (root / "capture.npz", root / "cal.json")
            with patch.object(measured_draft, "predict_solver", return_value=bias):
                first = measured_draft.run(*args, root / "first", local_frame=True)
                self.assertEqual(first["decision"], "ask")
                self.assertFalse((root / "first/draft").exists())
                second = measured_draft.run(
                    *args, root / "second", root / "reply.json", local_frame=True
                )
                self.assertTrue(second["step_round_trip_checked"])
                self.assertFalse(second["approved"])
                self.assertEqual(second["stage"], "after solver")
                self.assertEqual(second["frame"], "local")
