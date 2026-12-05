import json
from pathlib import Path
import tempfile
import unittest

import cadquery as cq

from cadbench import loft19_eval, sections23 as s


def rectangle(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def region(x, y, w, h, *holes):
    return dict(outer=rectangle(x, y, w, h), holes=list(holes))


class SectionTests(unittest.TestCase):
    def test_bridge_replay_and_edit(self):
        block = cq.Workplane("XY").box(20, 10, 12)
        bridge = block.cut(cq.Workplane("XY").box(8, 14, 4)).translate((11, 5, 21)).val()
        recipe = json.loads(json.dumps(s.extract(loft19_eval.triangles(bridge), 3)))
        self.assertEqual(recipe["source_genus"], 1)
        self.assertEqual(list(map(len, recipe["layers"])), [1, 2, 1])
        self.assertEqual(recipe["levels_mm"], [15, 19, 23, 27])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "part.step"
            cad = s.export(recipe, path)
            self.assertAlmostEqual(cad.Volume(), bridge.Volume())
            self.assertEqual(s.genus(cad), 1)
            self.assertAlmostEqual(cad.BoundingBox().xmin, 1)
            recipe["levels_mm"][-1] += 1
            edited = s.export(recipe, path.with_name("edit.step"))
            self.assertAlmostEqual(edited.Volume(), cad.Volume() + 200)
            with self.assertRaises(FileExistsError):
                s.export(recipe, path)

    def test_three_openings(self):
        holes = [rectangle(x, 1, 1, 2) for x in (1, 3, 5)]
        body = s.build(
            dict(schema=s.SCHEMA, levels_mm=[0, 2], layers=[[region(0, 0, 7, 4, *holes)]])
        )
        recipe = s.extract(loft19_eval.triangles(body), 1)
        self.assertEqual(len(recipe["layers"][0][0]["holes"]), 3)
        self.assertEqual(s.genus(s.build(recipe)), 3)

    def test_island_in_recess(self):
        base = region(0, 0, 10, 10)
        ledge = region(0, 0, 10, 10, rectangle(1, 1, 8, 8))
        island = region(2, 2, 4, 4)
        shape = s.build(
            dict(schema=s.SCHEMA, levels_mm=[0, 1, 3], layers=[[base], [ledge, island]])
        )
        recipe = s.extract(loft19_eval.triangles(shape), 2)
        self.assertEqual(list(map(len, recipe["layers"])), [1, 2])
        self.assertAlmostEqual(s.build(recipe).Volume(), 204)

    def test_invalid_sections(self):
        for layer in [
            [region(0, 0, 2, 2, rectangle(3, 3, 1, 1))],
            [region(0, 0, 2, 2, rectangle(0, 0, 1, 1))],
            [region(0, 0, 4, 4), region(1, 1, 1, 1)],
            [region(0, 0, 4, 4), region(2, 1, 4, 1)],
            [region(0, 0, float("nan"), 4)],
            [dict(outer=[[0, 0], [5, 4], [0, 4], [2, 0]], holes=[])],
        ]:
            with self.subTest(layer=layer), self.assertRaises(ValueError):
                s.validate(dict(schema=s.SCHEMA, levels_mm=[0, 1], layers=[layer]))

    def test_disconnected_rejected_before_publication(self):
        recipe = dict(
            schema=s.SCHEMA,
            levels_mm=[0, 1, 2],
            layers=[[region(0, 0, 1, 1)], [region(4, 0, 1, 1)]],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "part.step"
            with self.assertRaises(ValueError):
                s.export(recipe, path)
            self.assertFalse(path.exists())

    def test_reject_open_mesh_and_unbounded_layers(self):
        mesh = loft19_eval.triangles(cq.Workplane("XY").box(1, 1, 1).val())
        with self.assertRaises(ValueError):
            s.extract(mesh[:-1])
        with self.assertRaises(ValueError):
            s.extract(mesh, 25)
