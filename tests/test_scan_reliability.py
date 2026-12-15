"""Synthetic unit checks independent of the study panels."""

import json
from types import SimpleNamespace
import unittest

import cadquery as cq
import numpy as np

from formacad.data import camera
from formacad.inspect import scan_reliability
from formacad.kernel import program
from formacad.solvers import type_search


def example(*rows, other=None):
    code = [["box", 80, 68, 40], *rows, ["move", 0, 0, 0]]
    mesh = program.triangles(code) if other is None else program.tessellate(other)
    obs = camera.render(mesh, dict(center_mm=np.zeros(3), pitch_mm=1.0))
    scene = type_search.Scene(obs)
    draft = scene.render(code, [0, 0, 0])
    rays = SimpleNamespace(obs=obs, seen=scene.seen, depth=scene.depth)
    inspection = dict(
        supported_verifiers={"offset": "pass"},
        offsets_mm=[0.0] * 6,
        noise_estimates_mm=[0.1] * 6,
    )
    return rays, draft, inspection


class ScanReliability(unittest.TestCase):
    def checked(self, scene, draft, inspection, reason):
        result = scan_reliability.measure(scene, draft, inspection)
        self.assertEqual(result["reason"], reason)
        self.assertEqual(result["contradiction"], reason in ("pilot slope", "rim shape"))
        json.dumps(result, allow_nan=False)
        return result

    def test_missing_evidence_and_tilt(self):
        scene, draft, screen = example()
        self.checked(scene, draft, screen, "pass")
        for changed in (
            {},
            dict(screen, supported_verifiers={"offset": "occluded returns"}),
            dict(screen, offsets_mm=[]),
            dict(screen, noise_estimates_mm=[np.inf] * 6),
        ):
            self.checked(scene, draft, changed, "unavailable")
        draft.tilt[:] = [1.5, 1.5, 0]
        self.checked(scene, draft, screen, "tilt limit")
        draft.tilt[:] = [0, 0, 0]
        scene.depth[2, 64, 64] = np.nan
        self.checked(scene, draft, screen, "unavailable")

    def test_blind_disks_need_opposing_losses_over_material(self):
        scene, draft, screen = example(["through", "top", 0, 0, 14])
        self.checked(scene, draft, screen, "pass")
        scene.seen[2, 64:68, 78:82] = False
        self.checked(scene, draft, screen, "pass")
        scene.seen[5, 64:68, 78:82] = False
        outcome = self.checked(scene, draft, screen, "pass")
        self.assertEqual(outcome["blind_axes"], 1)
        scene.seen[[0, 3], 61:65, 75:79] = False
        outcome = self.checked(scene, draft, screen, "blind patch")
        self.assertEqual(outcome["blind_axes"], 2)
        scene.seen[5, 65, 79] = True
        self.checked(scene, draft, screen, "pass")

    def test_support_measured_on_each_projected_copy(self):
        scene, draft, screen = example(["blind", "bottom", -20, 0, 12, 8], ["linear", 2, 40, 0])
        self.checked(scene, draft, screen, "pass")
        scene.seen[5, 56:72, 76:92] = False
        outcome = self.checked(scene, draft, screen, "mouth support")
        self.assertEqual(outcome["weak_mouths"], 1)
        self.assertEqual(outcome["obscured_mouths"], 1)
        # Reinstating some local evidence leaves an ambiguous capture.
        # It only triggers the veto in combination with a blind disk.
        scene.seen[5, 56:72, 76:82] = True
        outcome = self.checked(scene, draft, screen, "pass")
        self.assertEqual(outcome["weak_mouths"], 1)
        scene.seen[[0, 3], 61:65, 75:79] = False
        self.checked(scene, draft, screen, "mouth support")

    def test_rounded_pocket_contradicts_slot_and_square_corners(self):
        stock = cq.Workplane("XY").box(80, 68, 40)
        pocket = cq.Workplane("XY", origin=(0, 0, 20)).rect(34, 20).extrude(-8)
        shape = stock.cut(pocket.edges("|Z").fillet(6)).val()
        for kind in ("slot", "pocket"):
            cut = [kind, "top", 0, 0, 34, 20, 8]
            self.checked(*example(cut), "pass")
            scene, draft, screen = example(cut, other=shape)
            self.checked(scene, draft, screen, "rim shape")
            # A single displaced end is insufficient.
            scene.depth[2, :, :64] = draft.image[0][2, :, :64]
            self.checked(scene, draft, screen, "pass")

    def test_flat_pilot_vs_point_and_noise_margin(self):
        # Same outer wall and shoulder, different terminal surface.
        stock = cq.Workplane("XY").box(80, 68, 40)
        top = cq.Workplane("XY", origin=(0, 0, 20))
        tool = top.circle(9).extrude(-5).union(top.circle(5).extrude(-14))
        tip = cq.Solid.makeCone(5, 0, 3, cq.Vector(0, 0, 6), cq.Vector(0, 0, -1))
        shape = stock.cut(tool.union(tip)).val()
        step = ["counterbore", "top", 0, 0, 10, 14, 18, 5]
        self.checked(*example(step), "pass")
        scene, draft, screen = example(step, other=shape)
        self.checked(scene, draft, screen, "pilot slope")
        self.checked(scene, draft, dict(screen, noise_estimates_mm=[0.8] * 6), "pass")

    def test_negative_side_pilot_and_uniform_offset(self):
        scene, draft, screen = example(["countersink", "left", -5, 8, 10, 14, 18, 5])
        scene.depth[3] += 0.3
        screen["offsets_mm"][3] = 0.3
        self.checked(scene, draft, screen, "pass")
        # On the negative X view, columns increase along Y and rows along Z.
        scene.depth[3, 70:74, 57:61] += 1.2
        self.checked(scene, draft, screen, "pilot slope")
