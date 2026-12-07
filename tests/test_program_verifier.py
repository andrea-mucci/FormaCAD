"""The learned path must refuse local contradictions and roll back bad fits."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from formacad.cli import propose
from formacad.kernel import program
from formacad.solvers import program_fit


class ProgramVerifier(unittest.TestCase):
    code = [["box", 54, 46, 32], ["move", 0, 0, 0]]

    def test_collapsed_pole_triangles_never_reach_native_distance(self):
        collapsed = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]])
        solid = program.triangles(self.code)
        with patch.object(program_fit.stock_family, "_surface") as native:
            program_fit._surface(np.concatenate([solid, collapsed]))
            vertices, faces = native.call_args.args
            faces = faces.reshape(-1, 3)
            self.assertEqual(len(faces), len(solid))
            np.testing.assert_allclose(vertices[faces], solid)
            with self.assertRaises(ValueError):
                program_fit._surface(collapsed)
            native.assert_called_once()

    def capture(self, size=64):
        obs = dict(
            center_mm=np.zeros(3),
            pitch_mm=np.asarray(70 / (size - 2)),
            mask=np.zeros((3, size, size), bool),
        )
        depth, mask = program_fit.images(program.triangles(self.code), obs, (0, 0))
        obs.update(
            depth_mm=depth[:3], mask=mask[:3], negative_depth_mm=depth[3:], negative_mask=mask[3:]
        )
        return obs

    def test_checks_every_view_at_both_resolutions(self):
        for size in (64, 128):
            obs = self.capture(size)
            program_fit.verify(self.code, obs)
            middle = size // 2
            for key in ("depth_mm", "negative_depth_mm"):
                for axis in range(3):
                    altered = {**obs, key: obs[key].copy()}
                    altered[key][axis, middle : middle + 3, middle : middle + 3] += 5
                    with self.assertRaises(ValueError):
                        program_fit.verify(self.code, altered)
            for key in ("mask", "negative_mask", "depth_mm", "negative_depth_mm"):
                obs[key][2, middle : middle + 4, middle : middle + 4] = 0
            with self.assertRaises(ValueError):
                program_fit.verify(self.code, obs)

    def test_fit_cannot_improve_by_using_its_own_rays(self):
        obs = self.capture()
        fit = program_fit._partition(64)
        altered = [["box", 54, 46, 36], self.code[-1]]
        # Corrupt only optimization rays. A matching trial must lose on untouched depth.
        obs["depth_mm"][2][fit & obs["mask"][2]] += 2
        with patch.object(program_fit, "_align", return_value=(altered, [0, 0])):
            result, info = program_fit.refine(self.code, obs)
        self.assertFalse(info["fit_accepted"])
        self.assertEqual(info["initial"], info["final"])
        self.assertEqual(result, self.code)

    def test_refusal_blocks_export_even_if_requested(self):
        obs = self.capture()
        obs["negative_depth_mm"][2, 29:35, 29:35] += 9
        with (
            TemporaryDirectory() as tmp,
            patch.object(propose.network, "load"),
            patch.object(propose.network, "predict", return_value=self.code),
        ):
            root = Path(tmp)
            np.savez(root / "views.npz", **obs)
            (root / "weights").write_bytes(b"test")
            status = propose.run(
                root / "views.npz", root / "weights", root / "out", step_for_review=True
            )
            self.assertFalse(status["accepted"])
            self.assertFalse(status["step_reopened"])
            draft = root / "out" / "draft"
            self.assertFalse((draft / "review.step").exists())
            record = json.loads((draft / "proposal.json").read_text())
            self.assertEqual(record["status"], "refused")
            self.assertIsNone(record["after_solver"])


class RefusalControls(unittest.TestCase):
    def test_intents_and_paired_counts(self):
        from scripts import check_refusals as controls

        self.assertEqual(len(set(controls.KINDS)), 55)
        self.assertEqual(len(controls.UNSUPPORTED), 15)
        rows = []
        for kind in controls.KINDS:
            target = controls.reference(kind, 123)
            if kind in controls.UNSUPPORTED:
                self.assertIsNone(target)
            else:
                program.validate(target)
            for level in controls.LEVELS:
                for i in range(2):
                    rows.append(
                        dict(
                            kind=kind,
                            noise=level,
                            camera=len(rows),
                            accepted=i == 0,
                            complete=i == 0 and target is not None,
                        )
                    )
        result = controls.aggregate(rows, 2)
        self.assertEqual(result["ball bottom"]["30"]["wrong"], 1)
        self.assertEqual(result["ball bottom"]["30"]["attempted"], 2)
        self.assertEqual(result["yaw 3"]["10"]["wrong"], 0)
        with self.assertRaises(ValueError):
            controls.aggregate(rows[:-1] + [rows[0]], 2)
