"""Paired dropout can mimic a through opening in otherwise accurate drafts."""

import unittest

import numpy as np

from formacad.data import camera
from formacad.inspect import scan_screen
from formacad.kernel import program
from formacad.solvers import type_search


class SupportedVerifier(unittest.TestCase):
    def test_paired_dropout_preserves_legacy_rejection_and_remaining_surface_checks(self):
        code = [["box", 68, 66, 32], ["move", 0, 0, 0]]
        obs = camera.render(program.triangles(code), dict(center_mm=np.zeros(3), pitch_mm=0.7))
        # Two independently positioned lost patches intersect over 3x4 rays.
        for prefix, rows in zip(camera.VIEWS, [slice(52, 66), slice(63, 76)], strict=True):
            obs[prefix + "mask"][2, rows, 62:66] = False
            obs[prefix + "depth_mm"][2, rows, 62:66] = 0
        scene = type_search.Scene(obs)
        draft = scene.render(code, [0, 0, 0])
        control = scan_screen.measure(scene, draft)
        screen = scan_screen.measure(scene, draft, dropout_aware=True)
        self.assertEqual(screen["verifiers"], control["verifiers"])
        self.assertEqual(screen["verifiers"]["fixed"], "unexplained opening")
        self.assertEqual(screen["supported_verifiers"]["fixed"], "pass")
        self.assertEqual(screen["missing_evidence"][0]["components"], {"unsupported_rim": 1})
        # A later projection must still reject contradictory depth.
        obs["negative_depth_mm"][2, 52:54, 72:74] += 8
        screen = scan_screen.measure(type_search.Scene(obs), draft, dropout_aware=True)
        self.assertEqual(screen["verifiers"]["fixed"], "unexplained opening")
        self.assertEqual(screen["supported_verifiers"]["fixed"], "occluded returns")
        # Waiving a coincidence cannot waive the original local support requirement.
        obs["mask"][2, :49] = False
        obs["depth_mm"][2, :49] = 0
        screen = scan_screen.measure(type_search.Scene(obs), draft, dropout_aware=True)
        self.assertEqual(screen["supported_verifiers"]["fixed"], "insufficient local support")

    def test_coincident_rays_depend_on_measured_loss_and_visible_depth(self):
        seen = np.ones((6, 48, 48), bool)
        expected = np.zeros(seen.shape)
        actual = expected.copy()
        seen[[2, 5], 20:22, 20:22] = False

        def evidence():
            return scan_screen._opening_evidence(
                seen, actual, np.ones_like(seen), expected, 0.6, [0.2] * 6, 2
            )

        self.assertEqual(evidence()["components"], {"supported_void": 1})
        seen[2, :9] = False
        seen[5, -9:] = False
        self.assertFalse(evidence()["reject"])
        self.assertEqual(evidence()["components"], {"chance": 1})
        actual[5, 19, 20:22] = 5
        self.assertTrue(evidence()["reject"])
        self.assertEqual(evidence()["components"], {"recessed": 1})

    def test_gate_requires_paired_v3_and_five_percentage_points_of_all_complete(self):
        def row(before, after, v3=1):
            return (
                dict(verifiers=dict(fixed=before), supported_verifiers=dict(fixed=after)),
                1,
                v3,
            )

        passed = row("pass", "pass")
        saved = row("unexplained opening", "pass")
        unsafe = row("unexplained opening", "pass", 0)
        rows = [passed] * 19 + [saved]
        result = scan_screen.support_gate(rows, "fixed")
        self.assertTrue(result["enabled"])
        self.assertEqual(result["complete_gain"], 1)
        self.assertEqual(result["diagnosis"], {"pass": 1})
        self.assertFalse(scan_screen.support_gate(rows + [passed], "fixed")["enabled"])
        self.assertFalse(scan_screen.support_gate(rows + [unsafe], "fixed")["enabled"])
        with self.assertRaises(ValueError):
            scan_screen.support_gate([row("unexplained opening", "pass", None)], "fixed")
        screens = [saved[0], scan_screen.failure(dropout_aware=True)]
        self.assertEqual(
            scan_screen.first_failures(screens, "fixed", True),
            {"pass": 1, "unavailable": 1},
        )
