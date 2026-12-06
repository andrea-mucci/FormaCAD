import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from formacad.cli import measured_draft
from formacad.data import opposing
from formacad.eval import alignment as study
from formacad.inspect import alignment, uncertainty


class Alignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.part = dict(
            solid="cylinder",
            through=True,
            width=45.0,
            length=45.0,
            height=18.0,
            diameter=13.0,
            depth=18.0,
            center=[4.0, -3.0, 11.0],
        )
        cls.front, cls.both = opposing.capture(cls.part, 45)

    def test_fixed_panel_and_valid_capture(self):
        self.assertEqual([len(split) for split in study.frozen().values()], [96, 128])
        self.assertEqual(alignment.screen(self.front)["status"], "unavailable_three_views")
        result = alignment.screen(self.both)
        self.assertEqual(result["status"], "consistent")
        translated = dict(self.both, center_mm=self.both["center_mm"] + [100.0, -100.0, -90.0])
        self.assertAlmostEqual(alignment.screen(translated)["score"], result["score"])

    def test_missing_any_view_fails_closed(self):
        for i in range(6):
            self.assertEqual(
                alignment.screen(study.missing(self.both, i))["status"],
                "reject_insufficient_evidence",
            )

    def test_edge_and_tilt_are_independent(self):
        shifted = dict(self.both)
        for key in ("negative_mask", "negative_depth_mm"):
            shifted[key] = np.roll(self.both[key], 2, axis=2)
        self.assertGreater(alignment.diagnostics(shifted)["patch_pixels"], alignment.LIMIT)
        tilted = self.tilt()
        self.assertGreater(alignment.diagnostics(tilted)["tilt_discrepancy"], alignment.LIMIT)
        self.assertEqual(alignment.screen(tilted)["status"], "reject_disagreement")

    def tilt(self):
        depth = self.both["negative_depth_mm"].copy()
        depth[2] += (np.arange(64) - 31.5) * 0.02 * self.both["negative_mask"][2]
        return dict(self.both, negative_depth_mm=depth)

    def test_no_reply_or_local_override(self):
        with TemporaryDirectory() as tmp, patch.object(measured_draft, "predict_solver") as solver:
            root = Path(tmp)
            source, cal, reply = (root / name for name in ("rays.npz", "cal.json", "reply.json"))
            np.savez(source, **self.tilt())
            cal.write_text(
                json.dumps(
                    dict(views=6, calibration=uncertainty.calibrate([(self.part, self.part)] * 30))
                )
            )
            reply.write_text(json.dumps(dict(solid="cylinder", through=True, measurements_mm={})))
            result = measured_draft.run(source, cal, root / "initial", local_frame=True)
            self.assertEqual(result["decision"], "ask")
            self.assertIn("realign", result["questions"][0])
            self.assertFalse((root / "initial/draft").exists())
            with self.assertRaises(ValueError):
                measured_draft.run(source, cal, root / "override", reply, local_frame=True)
            solver.assert_not_called()
