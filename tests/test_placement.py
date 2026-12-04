import json
from pathlib import Path
import tempfile
import unittest

from cadbench import import_cq, import_fc
from cadbench.design import build, compare_shapes, resolve
from cadbench.phase1 import read_shape
from cadbench.placement import compile_graph, export, oracle


def sample():
    return dict(
        parameters=dict(width=90, depth=60, thickness=7, xpos=26, ypos=8, span=18, size=6),
        openings=[
            dict(kind="slot_y", x="-xpos", y="ypos", length="span", width="size"),
            dict(kind="slot_x", x="xpos", y="-ypos", length="span", width="size"),
            dict(kind="hole", x=0, y=0, diameter="size"),
        ],
        edits=[{"xpos": 20}, {"ypos": -5}, {"size": 8}],
    )


class PlacementTests(unittest.TestCase):
    def test_invalid_or_colliding_edits(self):
        for change in [
            {},
            {"xpos": 26},
            {"unknown": 2},
            {"span": 6},
            {"span": 4},
            {"size": 0},
            {"ypos": 25},
            {"xpos": 1},
            {"size": False},
            {"thickness": float("nan")},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                compile_graph(dict(sample(), edits=[change]))
        graph = compile_graph(sample())
        with self.assertRaises(ValueError):
            resolve(graph, {"xpos": 44})

    def test_restrict_references_and_extra_fields(self):
        for change in [
            {"x": "2*xpos"},
            {"x": 3},
            {"y": "--ypos"},
            {"length": "other"},
            {"angle": 45},
            {"kind": "slot"},
        ]:
            request = sample()
            request["openings"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compile_graph(request)
        request = sample()
        request["parameters"]["extra"] = 3
        with self.assertRaises(ValueError):
            compile_graph(request)

    def test_equal_volume_and_signed_offsets(self):
        request = sample()
        graph = compile_graph(request)
        nominal = build(graph)[0]
        shifted = build(graph, {"ypos": -5})[0]
        self.assertAlmostEqual(nominal.Volume(), shifted.Volume(), places=6)
        self.assertEqual(compare_shapes(nominal, shifted)["status"], "fail")
        self.assertTrue(compare_shapes(shifted, oracle(request, {"ypos": -5}))["ok"])
        # A point in the shifted vertical slot and one just beyond its width.
        self.assertFalse(shifted.Solids()[0].isInside((-26, 1, 3)))
        self.assertTrue(shifted.Solids()[0].isInside((-20, -5, 3)))

    def test_native_edits_and_generated_program_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "example"
            result = export(sample(), out)
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["checks"]), 4)
            native = json.loads((out / "native.json").read_text())
            self.assertTrue(native["sketches"][0]["fully_constrained"])
            for graph in [
                import_cq.extract(out / "part.py"),
                import_fc.extract(out / "part.FCStd", Path(d) / "ref.brep"),
            ]:
                for probe in result["checks"]:
                    prefix = "Param_" if "Param_width" in graph["parameters"] else ""
                    edit = {prefix + k: v for k, v in probe["edit"].items()}
                    rebuilt = build(graph, edit or None)[0]
                    self.assertTrue(compare_shapes(rebuilt, read_shape(out / probe["step"]))["ok"])
            with self.assertRaises(FileExistsError):
                export(sample(), out)
