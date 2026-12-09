"""Contracts for observed labels, registration bounds and the v2 sanity gate."""

from copy import deepcopy
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.data import camera, readable
from formacad.eval import scan_frame as scan
from formacad.kernel import program
from scripts import check_scan_frame as study, replay_scan_frame as portable
from scripts.check_scan_frame import sanity_summary


BOX = [["box", 60, 45, 22], ["through", "top", 11, 4, 12], ["move", 55, -26, 14]]


class ScanFrame(unittest.TestCase):
    def test_pivot_and_legacy_stream(self):
        tri = program.triangles(BOX)
        center = (tri.max((0, 1)) + tri.min((0, 1))) / 2
        matrix, shift = scan.pose(tri, 75)
        old_matrix, old_shift = scan.pose(tri, 75, legacy=True)
        np.testing.assert_array_equal(matrix, old_matrix)
        np.testing.assert_allclose(matrix @ center + shift, center + old_shift)
        self.assertLessEqual(np.linalg.norm(old_shift), 1)
        code, posed, obs = scan.capture(BOX, tri, 75)
        camera.validate_observation(obs)
        np.testing.assert_allclose(posed, tri @ matrix.T + shift)
        np.testing.assert_allclose(code[-1][1:], matrix @ BOX[-1][1:] + shift)
        old = readable.clean(tri, 75)
        self.assertEqual(
            camera.camera_digest(old),
            camera.camera_digest(camera.render(tri @ matrix.T + old_shift, old)),
        )

    def test_twist_and_turned_pattern(self):
        rotation = Rotation.from_euler("x", 1, degrees=True) * Rotation.from_euler(
            "z", 1.8, degrees=True
        )
        code = BOX[:-1] + [["yaw", 15], BOX[-1]]
        self.assertAlmostEqual(scan.label(code, rotation.as_matrix(), np.zeros(3))[-2][1], 16.8)
        code = [["cylinder", 60, 24], ["through", "bottom", 12, 0, 4], ["linear", 2, 4, 2], BOX[-1]]
        result = scan.label(code, rotation.as_matrix(), np.zeros(3))
        self.assertEqual(result[1][:2], ["through", "top"])
        self.assertEqual(len(result), 4)
        matrix = Rotation.from_euler("z", 1.8, degrees=True).as_matrix()[:2, :2]
        for i in (1, 2):
            np.testing.assert_allclose(result[i][2:4], matrix @ code[i][2:4])
        code[1][1] = "right"
        result = scan.label(code, rotation.as_matrix(), np.zeros(3))
        self.assertEqual(result[-2][0], "yaw")
        self.assertEqual(scan.canonical(result), result)

    def test_stride_one_mixed_support_and_depth(self):
        target = camera.render(program.triangles(BOX), dict(center_mm=BOX[-1][1:], pitch_mm=1))
        draft = deepcopy(target)
        key = "negative_depth_mm"
        # Pick an interior hit patch, crossing odd and even window origins.
        sl = (2, slice(53, 56), slice(53, 56))
        self.assertTrue(target["negative_mask"][sl].all())
        draft[key][sl] += 1
        self.assertEqual(scan.blocks(target, draft), (1, 1))
        draft[key][2, 53:55, 53:55] += 0.1
        draft["negative_mask"][2, 53, 53] = False
        self.assertEqual(scan.blocks(target, draft), (0, 1))
        draft[key][sl] += 0.1
        self.assertEqual(scan.blocks(target, draft), (0, 0))
        draft["pitch_mm"] *= 2
        with self.assertRaises(ValueError):
            scan.blocks(target, draft)

    def test_registration_is_bounded_even_far_from_origin(self):
        tri = program.triangles(BOX)
        rotation = Rotation.from_rotvec([0.11, 0, 0]).as_matrix()
        target = tri @ rotation.T + [8, 7, 5]
        matrix, shift = scan.register(target, tri)
        center = np.asarray(BOX[-1][1:])
        self.assertLessEqual(Rotation.from_matrix(matrix).magnitude(), math.radians(2.5) + 1e-10)
        self.assertLessEqual(np.linalg.norm(matrix @ center + shift - center), 3 + 1e-10)
        self.assertEqual(scan.geometry(target, tri), (0, 0))

    def test_projected_truth_complete_and_placement_independent_of_icp(self):
        tri = program.triangles(BOX)
        label, target, _ = scan.capture(BOX, tri, 12)
        score = scan.grade(label, label, target)
        self.assertEqual(score, dict(executable=1, exact=1, complete=1, geometry=1, geometry3=1))
        shifted = deepcopy(label)
        shifted[-1][1] += 0.8
        shifted[-1][2] += 0.8
        score = scan.grade(label, shifted, target)
        self.assertEqual((score["complete"], score["geometry"]), (0, 1))
        self.assertEqual(scan.geometry(target, program.triangles([BOX[0], BOX[-1]])), (0, 0))
        yaw = BOX[:-1] + [["yaw", 1], BOX[-1]]
        self.assertTrue(scan.close(scan.errors(BOX, yaw)))

    def test_gate_requires_all_500_and_counts_misses(self):
        rows = [
            dict(
                field="depth",
                scores=dict(
                    truth=[int(i < 495), 1], removed=[int(i < 25), 1], edited=[int(i < 25), 1]
                ),
            )
            for i in range(500)
        ]
        self.assertTrue(sanity_summary(rows)["passed"])
        with self.assertRaises(ValueError):
            sanity_summary(rows[:-1])
        rows[-1]["scores"]["removed"][0] = 1
        self.assertFalse(sanity_summary(rows)["passed"])

    def test_portable_export_is_grammar_only(self):
        pairs = [[BOX, None]] * 3
        with patch.object(
            study, "originals", return_value=({"private": "discard"}, pairs, [True] * 3)
        ):
            self.assertEqual(portable.strip(None, 0), pairs)
        foreign = deepcopy(BOX)
        foreign[1][1] = "unapproved text"
        with patch.object(study, "originals", return_value=({}, [[foreign, None]], [])):
            with self.assertRaises(ValueError):
                portable.strip(None, 0)

    def test_import_binds_every_case_and_keeps_decision_local(self):
        score = dict(executable=1, exact=1, complete=1, geometry=1, geometry3=1)
        meta = dict(camera="camera", truth=BOX, cuts=1)
        pairs = [[BOX, BOX]] * 3
        accepted = [True, False, False]
        result = dict(
            camera="camera",
            truth=study.digest_json(BOX),
            drafts=study.digest_json(pairs),
            scorer=study.fingerprint(),
            scores=[dict(e=score, f=score)] * 3,
        )
        rows = study.reconcile(meta, pairs, accepted, result)
        self.assertEqual([r["returned"] for r in rows], accepted)
        for key in ("camera", "truth", "drafts", "scorer"):
            with self.assertRaises(ValueError):
                study.reconcile(meta, pairs, accepted, {**result, key: "changed"})

    def test_failed_projected_rebuild_keeps_all_primary_controls(self):
        tri = program.triangles(BOX)
        with (
            patch.object(readable, "sample", return_value=(BOX, tri)),
            patch.object(program, "triangles", side_effect=[tri, tri, ValueError("rejected")]),
            patch.object(scan, "geometry", side_effect=[(1, 1), (0, 0), (0, 1)]),
        ):
            row = study.controls(0)
        self.assertEqual(row["projected_failure"], "ValueError")
        self.assertEqual(
            row["scores"], dict(truth=(1, 1), removed=(0, 0), edited=(0, 1), projected=(0, 0))
        )
        totals = sanity_summary([row] * 500)
        self.assertEqual(totals["projected_failures"], 500)
        self.assertTrue(totals["passed"])
