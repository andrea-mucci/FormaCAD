"""Paired observation checks on a fixed final CAD draft."""

from types import SimpleNamespace
import unittest

import numpy as np

from formacad.data import camera
from formacad.inspect import mouth_guard, scan_screen
from formacad.kernel import program
from formacad.solvers import type_search


def example(face="top"):
    code = [
        ["box", 80, 66, 32],
        ["blind", face, -16, 0, 20, 8],
        ["linear", 2, 32, 0],
        ["move", 0, 0, 0],
    ]
    obs = camera.render(program.triangles(code), dict(center_mm=np.zeros(3), pitch_mm=1.0))
    scene = type_search.Scene(obs)
    draft = scene.render(code, [0, 0, 0])
    screen = scan_screen.measure(scene, draft, modes=("offset",), dropout_aware=True)
    # No render method, target or fit available at veto time.
    rays = SimpleNamespace(obs=obs, seen=scene.seen, depth=scene.depth)
    return rays, draft, screen


class MouthGuard(unittest.TestCase):
    def test_no_new_permission_and_fail_closed(self):
        scene, draft, screen = example()
        self.assertEqual(mouth_guard.measure(scene, draft, screen)["reason"], "pass")
        for changed in (
            dict(screen, supported_verifiers={"offset": "unexplained opening"}),
            dict(screen, offsets_mm=[]),
            dict(screen, noise_estimates_mm=[np.nan] * 6),
            {},
        ):
            self.assertEqual(mouth_guard.measure(scene, draft, changed)["reason"], "unavailable")

    def test_coherent_rim_of_second_copy_and_exclusions(self):
        scene, draft, screen = example()
        scene.depth[2, 61:67, 88:91] -= 8
        proposal = draft.image[0].copy()
        lengths = len(draft.code)
        outcome = mouth_guard.measure(scene, draft, screen)
        self.assertEqual(outcome["reason"], "rim disagreement")
        self.assertEqual(outcome["run_px"], 18)
        # Missing measurements and unrelated marks on the face provide no evidence.
        scene.seen[2, 61:67, 88:91] = False
        scene.depth[2, 46:50, 78:82] -= 8
        self.assertEqual(mouth_guard.measure(scene, draft, screen)["reason"], "pass")
        self.assertEqual(len(draft.code), lengths)
        np.testing.assert_array_equal(proposal, draft.image[0])

    def test_offset_noise_and_split_support_across_two_openings(self):
        scene, draft, screen = example("bottom")
        scene.depth[5, 61:67, 88:91] += 1.7
        self.assertEqual(mouth_guard.measure(scene, draft, screen)["reason"], "rim disagreement")
        self.assertEqual(
            mouth_guard.measure(scene, draft, dict(screen, offsets_mm=[0.3] * 6))["reason"],
            "pass",
        )
        self.assertEqual(
            mouth_guard.measure(scene, draft, dict(screen, noise_estimates_mm=[0.4] * 6))["reason"],
            "pass",
        )
        # One long run with insufficient total support and 18 isolated pixels
        # on the other copy cannot be combined into a rejection.
        scene.seen[5, 61, 88] = False
        scene.depth[5, 60:66:2, 42:54:2] += 2
        evidence = mouth_guard.measure(scene, draft, screen)
        self.assertEqual(evidence, dict(reason="pass", run_px=17, disagreements=18))

    def test_polarity_separates_adjacent_runs(self):
        scene, draft, screen = example()
        for row in range(55, 61):
            scene.depth[2, row, 78:81] += 2 * (-1) ** row
        evidence = mouth_guard.measure(scene, draft, screen)
        self.assertEqual(evidence, dict(reason="pass", run_px=3, disagreements=18))

    def test_slope_and_single_rim_outlier(self):
        scene, draft, screen = example()
        # A linear residual is common to the opposing rays and the central ray.
        scene.depth[2] += np.linspace(-0.9, 0.9, scene.depth.shape[-1])[None, :]
        scene.depth[2, 63, 90] += 7
        self.assertEqual(mouth_guard.measure(scene, draft, screen)["reason"], "pass")
