import json
from pathlib import Path
import tempfile
import unittest

from cadbench import import_cq, import_fc
from cadbench.design import build, compare_shapes, resolve
from cadbench.phase1 import read_shape
from cadbench.unified_geometry import compile_graph, export, oracle


def feature(kind, x, y, **fields):
    return dict(
        dict(kind=kind, x=x, y=y, x_from="center", y_from="center", mirror="none"), **fields
    )


def sample():
    return dict(
        parameters=dict(
            width=140,
            depth=100,
            thickness=10,
            gap=12,
            row=24,
            col=30,
            bore=6,
            mouth=14,
            recess=3,
            length=18,
        ),
        features=[
            feature(
                "hole",
                "gap",
                "gap",
                x_from="right",
                y_from="bottom",
                mirror="both",
                diameter="bore",
            ),
            feature("slot_x", "-col", "row", length="length", width="bore"),
            feature("slot_y", "col", "row", length="length", width="bore"),
            feature("pocket", 0, "row", diameter="mouth", recess="recess"),
            feature("boss", 0, 0, diameter="mouth", height="recess"),
            feature("square", 0, "-row", side="bore"),
            feature("counterbore", "-col", 0, diameter="bore", mouth="mouth", recess="recess"),
            feature("countersink", "col", 0, diameter="bore", mouth="mouth"),
            feature("countersink", "col", "-row", diameter="bore", mouth="mouth", recess="recess"),
        ],
        edits=[dict(width=160, depth=110, gap=14), dict(bore=8, recess=4)],
    )


class UnifiedGeometryTests(unittest.TestCase):
    def test_mixed_plate_and_parameter_reuse(self):
        r = sample()
        graph = compile_graph(r)
        for edit in [{}, *r["edits"]]:
            solid = build(graph, edit or None)[0]
            self.assertTrue(compare_shapes(solid, oracle(r, edit))["ok"])
            s = solid.Solids()[0]
            p = r["parameters"] | edit
            for sx in (1, -1):
                for sy in (1, -1):
                    self.assertFalse(
                        s.isInside(
                            (sx * (p["width"] / 2 - p["gap"]), sy * (p["depth"] / 2 - p["gap"]), 5)
                        )
                    )
            self.assertEqual(s.isInside((0, 0, 13.5)), p["recess"] == 4)
            self.assertEqual(s.isInside((0, 24, 6.5)), p["recess"] == 3)
            self.assertFalse(s.isInside((-37, 24, 5)))
            self.assertFalse(s.isInside((30, 31, 5)))
            self.assertTrue(s.isInside((37, 24, 5)))

    def test_invalid_edits_and_stored_guards(self):
        graph = compile_graph(sample())
        for edit in [
            dict(gap=3),
            dict(col=0),
            dict(width=50),
            dict(thickness=4),
            dict(recess=10),
            dict(length=6),
            dict(mouth=6),
            dict(bore=0),
            dict(bore=float("nan")),
            dict(unknown=1),
        ]:
            with self.subTest(edit=edit):
                with self.assertRaises(ValueError):
                    compile_graph(dict(sample(), edits=[edit]))
                with self.assertRaises(ValueError):
                    resolve(graph, edit)
        # Reflection swaps all four holes but leaves the actual solid unchanged.
        for patch in [{}, {"gap": 12}, {"gap": 128}]:
            with self.assertRaises(ValueError):
                compile_graph(dict(sample(), edits=[patch]))
        r = sample()
        r["features"][0]["y"] = "row"
        r["features"][0]["y_from"] = "center"
        with self.assertRaisesRegex(ValueError, "unchanged geometry"):
            compile_graph(dict(r, edits=[{"gap": 128}]))

    def test_strict_schema(self):
        for patch in [
            dict(mirror="diagonal"),
            dict(x_from="top"),
            dict(y=3),
            dict(x=True),
            dict(x="gap*2"),
            dict(kind="thread"),
            dict(diameter=6),
            dict(extra=True),
        ]:
            r = sample()
            r["features"][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                compile_graph(r)
        r = sample()
        r["parameters"]["unused"] = 1
        with self.assertRaises(ValueError):
            compile_graph(r)

    def test_native_and_program_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plate"
            result = export(sample(), out)
            self.assertTrue(result["ok"])
            self.assertEqual(len(result["checks"]), 3)
            self.assertEqual(json.loads((out / "result.json").read_text()), result)
            for graph in [
                import_cq.extract(out / "part.py"),
                import_fc.extract(out / "part.FCStd", Path(tmp) / "ref.brep"),
            ]:
                prefix = "Param_" if "Param_width" in graph["parameters"] else ""
                for probe in result["checks"]:
                    edit = {prefix + k: v for k, v in probe["edit"].items()}
                    self.assertTrue(
                        compare_shapes(
                            build(graph, edit or None)[0], read_shape(out / probe["step"])
                        )["ok"]
                    )
            with self.assertRaises(FileExistsError):
                export(sample(), out)
