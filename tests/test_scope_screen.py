"""Fresh scope shapes, paired shift interventions and development-only screen decisions."""

import copy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
from scipy import ndimage

from formacad.data import camera, readable
from formacad.eval import scan_frame
from formacad.inspect import scan_screen
from formacad.kernel import program
from formacad.solvers import type_search
from scripts import aperture_panel, calibrate_screen, scope_geometry


class ScopeScreen(unittest.TestCase):
    def test_all_eight_classes_build_at_distinct_development_seeds(self):
        for i, name in enumerate(scope_geometry.FAMILIES):
            with self.subTest(name=name):
                a = scope_geometry.novel(20 * i, 1932)
                b = scope_geometry.novel(20 * i, 1933)
                self.assertEqual(a.shape[1:], (3, 3))
                self.assertTrue(np.isfinite(a).all())
                self.assertFalse(np.array_equal(a, b))

    def test_four_conditions_pair_designs_and_only_relabel_tilt(self):
        code = [["box", 80, 72, 30], ["move", 3, 7, 9]]
        tri = program.triangles(code)
        seed = [61, 511]
        label, target, clean = scan_frame.capture(code, tri, seed)
        ordinary = readable.noisy(clean, seed)
        for condition in scope_geometry.SHIFTS:
            with self.subTest(condition=condition):
                other_label, other_target, obs = scope_geometry.shifted(code, tri, seed, condition)
                camera.validate_observation(obs)
                if condition == "tilt":
                    # Rotation angle of the Z axis excludes yaw, directly measuring residual tilt.
                    top = tri[np.argmax(tri.mean(1)[:, 2])]
                    k = np.where((tri == top).all(axis=(1, 2)))[0][0]
                    a, b, c = other_target[k]
                    normal = np.cross(b - a, c - a)
                    tilt = np.rad2deg(np.arccos(abs(normal[2]) / np.linalg.norm(normal)))
                    self.assertLessEqual(3, tilt)
                    self.assertLessEqual(tilt, 5)
                    self.assertNotEqual(other_label, label)
                    continue
                self.assertEqual(label, other_label)
                np.testing.assert_array_equal(target, other_target)
                for prefix in camera.VIEWS:
                    for idx in range(3):
                        mask = obs[prefix + "mask"][idx]
                        old_mask = ordinary[prefix + "mask"][idx]
                        d = obs[prefix + "depth_mm"][idx][mask]
                        noisy = ordinary[prefix + "depth_mm"][idx][mask]
                        ref = clean[prefix + "depth_mm"][idx][mask]
                        if condition == "eroded":
                            np.testing.assert_array_equal(
                                mask, old_mask & ndimage.binary_erosion(clean[prefix + "mask"][idx])
                            )
                            np.testing.assert_array_equal(d, noisy)
                        else:
                            np.testing.assert_array_equal(mask, old_mask)
                            if condition == "bias":
                                self.assertAlmostEqual(float(np.std(d - noisy)), 0.25, places=4)
                                self.assertLessEqual(abs(float(np.mean(d - noisy))), 0.4001)
                            else:
                                self.assertAlmostEqual(float(np.std(d - ref)), 0.8, delta=0.035)

    def test_shift_batch_equals_individual_archives_and_resumes(self):
        def archive(data):
            stream = BytesIO()
            np.savez_compressed(stream, **data)
            return stream.getvalue()

        # Exercise the real procedural sampler at a separate test-only range.
        with patch.dict(aperture_panel.START, dict.fromkeys(aperture_panel.SHIFT, 101)):
            with (
                patch.object(readable, "sample", wraps=readable.sample) as source,
                patch.object(scan_frame, "capture", wraps=scan_frame.capture) as ordinary,
                patch.object(scope_geometry, "_tilted", wraps=scope_geometry._tilted) as tilted,
            ):
                paired = {p: archive(data) for p, data in aperture_panel.shift_captures(0)}
            self.assertEqual((source.call_count, ordinary.call_count, tilted.call_count), (1, 1, 1))
            self.assertEqual(set(paired), set(aperture_panel.SHIFT))
            for p in paired:
                with self.subTest(condition=p):
                    self.assertTrue(paired[p] == archive(aperture_panel.generate(p, 0)))
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for p, contents in paired.items():
                    if p != "eroded":
                        (folder / (p + "-0000.npz")).write_bytes(contents)
                first = (folder / "ordinary-0000.npz").stat().st_ino
                with patch.object(aperture_panel.common, "cool"):
                    seals = aperture_panel.prepare_shifts((folder, 0))
                self.assertEqual((folder / "ordinary-0000.npz").stat().st_ino, first)
                self.assertEqual(len(seals), 10)
                self.assertTrue((folder / "eroded-0000.npz").read_bytes() == paired["eroded"])

    def test_fixed_screen_parity_and_capture_only_scores(self):
        code = [["box", 68, 66, 32], ["pocket", "top", 0, 0, 19, 16, 8], ["move", 0, 0, 0]]
        obs = camera.render(program.triangles(code), dict(center_mm=np.zeros(3), pitch_mm=0.7))
        for bad in (False, True):
            if bad:
                obs["depth_mm"][2, 60:65, 65:69] += 9
            scene = type_search.Scene(obs)
            draft = scene.render(code, [0, 0, 0])
            result = scan_screen.measure(scene, draft)
            self.assertEqual(scene.verify(draft), result["verifiers"]["fixed"] == "pass")
            self.assertEqual(set(result["verifiers"]), set(scan_screen.VERIFIERS))
            self.assertEqual(result["checks"]["s4"] > 0, bad)
            self.assertEqual(result["checks"]["s1"] > 0, bad)

    def test_nonrectangular_prediction_is_screened_for_a_wrong_pocket_wall(self):
        code = [["box", 68, 66, 32], ["blind", "top", 0, 0, 20, 8], ["move", 0, 0, 0]]
        obs = camera.render(program.triangles(code), dict(center_mm=np.zeros(3), pitch_mm=0.7))
        scene = type_search.Scene(obs)
        draft = scene.render(code, [0, 0, 0])
        from formacad.solvers import gated_search

        _, _, view, mouth = next(gated_search.footprints(scene, draft, 1))
        band = mouth & (ndimage.distance_transform_edt(mouth) <= 2)
        obs["depth_mm"][view][band] += 5.0
        changed = type_search.Scene(obs)
        self.assertGreater(scan_screen.measure(changed, draft)["checks"]["wall"], 0.9)

    def test_flat_stock_estimates_recover_noise_and_independent_offsets(self):
        rng = np.random.default_rng(42)
        image = np.zeros((6, 90, 90))
        valid = np.ones_like(image, bool)
        true_offsets = np.linspace(-0.4, 0.4, 6)
        actual = image + true_offsets[:, None, None] + rng.normal(0, 0.38, image.shape)
        offsets, estimates = scan_screen.estimates(
            actual, valid, (image, valid), (image, valid), 0.6
        )
        np.testing.assert_allclose(offsets, true_offsets, atol=0.02)
        np.testing.assert_allclose(estimates, 0.38, atol=0.025)

    def test_gate_calibrates_on_complete_returns_and_refuses_control_sources(self):
        def row(i, scope=False):
            evidence = dict(
                checks=dict.fromkeys(scan_screen.CHECKS, 0.0),
                verifiers=dict.fromkeys(scan_screen.VERIFIERS, "pass"),
            )
            evidence["checks"]["s1"] = float(i)
            return dict(
                origin="learned",
                panel="devscope" if scope else "dev",
                group="hex",
                complete=not scope,
                geometry_v3=not scope,
                questions=False,
                noise_mm=0.3,
                dropout=0.1,
                screen=evidence,
            )

        ordinary = [row(i) for i in range(100)]
        scope = [row(i + 100, True) for i in range(12)]
        for r in ordinary[:5]:
            r["screen"]["verifiers"]["fixed"] = "local surface bias"
        report = calibrate_screen.select(ordinary, scope)
        self.assertEqual(report["policy"], {"verifier": "scaled", "thresholds": {"s1": 95.0}})
        self.assertEqual(report["scope"]["combined_complete_withheld"], 4)
        self.assertEqual(report["scope"]["classes"]["devscope/hex"]["caught"], 12)
        self.assertEqual(report["first_refusal_on_complete"]["all"]["local surface bias"], 5)
        self.assertEqual(scan_screen.route(scope[0]["screen"], False, report["policy"]), "ask")
        for replacement in (dict(origin="supplied"), dict(panel="test")):
            invalid = [dict(ordinary[0], **replacement), *ordinary[1:]]
            with self.assertRaises(ValueError):
                calibrate_screen.select(invalid, scope)
        with self.assertRaises(ValueError):
            calibrate_screen.select(ordinary, [dict(scope[0], panel="scope")])
        variant = copy.copy(report["verifier"]["scaled"])
        variant["complete_before_scope"] = 0
        self.assertTrue(calibrate_screen.verifier_gate(report["verifier"]["fixed"], variant))
        self.assertEqual(report["scope"]["auditor_combo"]["caught"], 12)
        variant["verified_wrong"] = 1
        self.assertFalse(calibrate_screen.verifier_gate(report["verifier"]["fixed"], variant))
        variant["verified_wrong"] = 0
        variant["returned_complete"] = 50
        self.assertFalse(calibrate_screen.verifier_gate(report["verifier"]["fixed"], variant))
