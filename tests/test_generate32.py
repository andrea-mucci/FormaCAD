import tempfile
import unittest
from pathlib import Path

import cadquery as cq
import numpy as np

from cadbench import (
    benchmark32,
    edit32,
    generate32,
    hull32,
    loft19_eval,
    region32_eval,
    repair29,
    sections23,
)
from cadbench.generate28 import read
from cadbench.organic16_mesh import targets


def observations(shape):
    return targets(loft19_eval.triangles(shape))[1]


class Reconstruction(unittest.TestCase):
    def test_transverse_openings_and_edit(self):
        shape = cq.Solid.makeBox(50, 40, 32, (11, 12, 13))
        shape = shape.cut(cq.Solid.makeBox(60, 10, 7, (6, 22, 18))).cut(
            cq.Solid.makeBox(11, 50, 6, (20, 7, 34))
        )
        arrays = observations(shape)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "fit"
            result = generate32.generate(arrays, folder)
            self.assertEqual(result["tunnels"], 2)
            benchmark32.exercise(folder)
            r = hull32.infer(arrays)
            before = hull32.export(r, Path(tmp) / "direct.step")
            self.assertEqual(sections23.genus(before), 2)
            self.assertTrue(
                np.allclose(before.Center().toTuple(), shape.Center().toTuple(), atol=1)
            )
            r["scale"][0] = float("nan")
            with self.assertRaises(ValueError):
                hull32.build(r)
            with self.assertRaises(ValueError):
                generate32.generate(arrays, folder)

    def test_occluded_recess_and_layer_edit(self):
        shape = cq.Solid.makeBox(60, 40, 20).cut(cq.Solid.makeBox(22, 18, 12, (19, 11, -1)))
        arrays = observations(shape)
        with self.assertRaisesRegex(ValueError, "hidden plane"):
            hull32.infer(arrays)
        _, tri = region32_eval.fixture(0)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "fit"
            self.assertEqual(generate32.generate(targets(tri)[1], folder)["candidate"], "region")
            self.assertEqual(
                edit32.edit(folder, "increase layer 1 by 10%", folder / "edit")["status"],
                "proposal",
            )
            self.assertGreater(
                repair29.reopen(folder / "edit/part.step").Volume(),
                repair29.reopen(folder / "part.step").Volume(),
            )
            self.assertEqual(
                edit32.edit(folder / "edit", "undo", folder / "back")["status"], "proposal"
            )
            self.assertEqual(read(folder / "recipe.json"), read(folder / "back/recipe.json"))
            self.assertEqual(
                edit32.edit(folder, "increase layer 9 by 10%", folder / "bad")["status"], "ask"
            )
            self.assertFalse((folder / "bad/part.step").exists())

    def test_preserve_unflagged_and_require_matching_undo(self):
        arrays = observations(cq.Solid.makeBox(48, 37, 20))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original"
            result = generate32.generate(arrays, original)
            self.assertEqual(result["action"], "review")
            selected = root / "selected"
            replay = generate32.select(arrays, original, selected)
            self.assertEqual(replay["candidate"], "prior")
            self.assertEqual(set(replay["comparisons"]), {"prior"})
            for name in ("part.step", "recipe.json"):
                self.assertEqual((original / name).read_bytes(), (selected / name).read_bytes())
            self.assertEqual(edit32.edit(selected, "undo", root / "bad")["status"], "ask")

    def test_replacement_keeps_original_step(self):
        box = cq.Solid.makeBox(48, 37, 20)
        hollow = box.cut(cq.Solid.makeBox(14, 12, 24, (10, 8, -2)))
        with tempfile.TemporaryDirectory() as tmp:
            prior = Path(tmp) / "plain"
            generate32.generate(observations(box), prior)
            dest = Path(tmp) / "proposal"
            result = generate32.select(observations(hollow), prior, dest)
            self.assertTrue(result["review_required"])
            self.assertEqual(result["tunnels"], 1)
            for name in ("part.step", "recipe.json", "decision.json"):
                self.assertEqual(
                    (prior / name).read_bytes(), (dest / result["previous"] / name).read_bytes()
                )

    def test_tilted_symmetric_fork_assignment(self):
        # This symmetric wall sample stalled the original sparse solver.
        from cadbench import region32

        family, tri = region32_eval.fixture(6)
        self.assertEqual(family, "fork")
        with tempfile.TemporaryDirectory() as tmp:
            decision, _ = region32.recover(targets(tri)[1], Path(tmp))
            self.assertEqual(decision["candidate"], "region")

    def test_learned_axis_votes(self):
        from cadbench import region32

        normals = np.repeat(np.eye(3), [40, 30, 20], axis=0)
        self.assertEqual(next(region32.frames(normals))[2].argmax(), 0)
        self.assertEqual(next(region32.frames(normals, normals[:, 2]))[2].argmax(), 2)
        with self.assertRaises(ValueError):
            next(region32.frames(normals, np.full(len(normals), np.nan)))

    def test_selection_and_denominators(self):
        prior = dict(loss=1.0, flagged=False)
        hull = dict(loss=0.9, eligible=True, flagged=False)
        self.assertEqual(generate32.choose(dict(prior=prior, hull=hull)), "prior")
        prior["flagged"] = True
        self.assertEqual(generate32.choose(dict(prior=prior, hull=hull)), "hull")
        hull["eligible"] = False
        self.assertIsNone(generate32.choose(dict(hull=hull)))
        good = dict(iou=0.8, same_genus=True)
        rows = [
            dict(
                project="a",
                choice="hull",
                before=dict(iou=0.7, same_genus=False),
                after=good,
                unflagged=None,
            ),
            dict(project="b", choice=None, before=None, after=None, unflagged=None),
        ]
        stats = benchmark32.summary(rows)
        self.assertEqual(stats["fixed"], 1)
        self.assertEqual(stats["after"]["mean_all"], 0.4)
        self.assertIsNone(stats["unflagged"]["mean_returned"])
        with self.assertRaises(ValueError):
            benchmark32.summary(rows + rows)
