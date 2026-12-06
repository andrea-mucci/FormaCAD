import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import benchmark31, edit31, generate31, profile31, ribbon31, ribbon31_eval
from cadbench.generate28 import read
from cadbench.organic16_mesh import targets


class Recovery(unittest.TestCase):
    def test_ribbon_roundtrip_followup_and_refusal(self):
        arrays = targets(ribbon31_eval.fixture(0))[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit = root / "fit"
            self.assertEqual(generate31.generate(arrays, fit)["candidate"], "ribbon")
            benchmark31.edit(fit)
            self.assertEqual(
                edit31.edit(fit, "increase width by 10%", root / "wide")["status"], "proposal"
            )
            edit31.edit(root / "wide", "undo that", root / "undo")
            self.assertEqual(read(root / "undo/recipe.json"), read(fit / "recipe.json"))
            self.assertEqual(edit31.edit(fit, "make it larger", root / "ask")["status"], "ask")
            self.assertFalse((root / "ask/part.step").exists())
            with self.assertRaises(ValueError):
                generate31.generate(arrays, fit)
            bad = read(fit / "recipe.json")
            bad["stations_mm"][0][3] = -1
            with self.assertRaises(ValueError):
                ribbon31.build(bad)

    def test_hole_edit_is_local_and_stale_undo_is_rejected(self):
        r = dict(
            schema=profile31.SCHEMA, holes_mm=[[[0, 0], [2, 0], [2, 2]], [[5, 5], [6, 5], [6, 6]]]
        )
        original = copy.deepcopy(r)
        revised = edit31.propose(r, "decrease hole 1 by 50%")
        self.assertEqual(r, original)
        self.assertEqual(revised["holes_mm"][0][0], [0.5, 0.5])
        self.assertEqual(revised["holes_mm"][1], r["holes_mm"][1])
        with self.assertRaises(ValueError):
            edit31.propose(r, "undo", dict(after="stale"))

    def test_visible_hole_and_depth_veto(self):
        tri = ribbon31_eval.fixture(1)
        a = targets(tri)[1]
        self.assertTrue(generate31.views(a, tri)["accepted"])
        a["depth_mm"] -= 20
        self.assertFalse(generate31.views(a, tri)["accepted"])
        mask = np.ones((20, 20), bool)
        mask[5:10, 5:10] = False
        self.assertEqual(generate31.openings(mask, np.ones_like(mask)), 1)
        mask[:6, 6] = False
        self.assertEqual(generate31.openings(mask, np.ones_like(mask)), 0)

    def test_transverse_wall_is_not_an_extrusion_floor(self):
        points = np.repeat([[0, 0, 0], [1, 0, 0], [0.5, 0, 0]], 20, axis=0)
        normals = np.repeat([[-1, 0, 0], [1, 0, 0], [1, 0, 0]], 20, axis=0)
        self.assertTrue(generate31.intermediate_plane(points, normals))
        self.assertTrue(generate31.intermediate_plane(points, normals, [1, 0, 0]))
        self.assertFalse(generate31.intermediate_plane(points, normals, [0, 0, 1]))

    def test_possible_recess_veto(self):
        from cadbench.profile31_eval import plate

        a = targets(plate(40, True)[0])[1]
        with tempfile.TemporaryDirectory() as tmp:
            report, mesh = generate31.recover(a, Path(tmp))
            self.assertIsNone(mesh)
            self.assertIn("pocket", report["reason"])
            self.assertFalse((Path(tmp) / "part.step").exists())

    def test_preserves_incumbent_and_rejects_duplicate_projects(self):
        def prior(arrays, output):
            output.mkdir()
            return dict(candidate="tube")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(generate31.generate30, "generate", prior),
            patch.object(generate31, "review", return_value={"accepted": False}),
        ):
            self.assertEqual(
                generate31.generate({}, Path(tmp) / "result", upstream={})["candidate"], "tube"
            )
        with self.assertRaises(ValueError):
            benchmark31.summarize([dict(project="x")] * 2)
