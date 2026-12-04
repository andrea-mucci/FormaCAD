"""Compound orientation, parent-local placement and editable round trips."""

import math
from pathlib import Path
import subprocess
import tempfile
import unittest

from cadbench import import_cq, import_fc
from cadbench.design import build, compare_shapes, resolve
from cadbench.unified_geometry import compile_graph, export, oracle, restore_frames


def sample():
    p = dict(
        width=180,
        depth=140,
        thickness=16,
        inset=30,
        row=15,
        outer=34,
        height=12,
        offset=7,
        bore=6,
        recess=9,
        entry=34,
        angle=20,
        tilt=-25,
    )

    def feature(kind, x, y, **kw):
        return dict(kind=kind, x=x, y=y, x_from="center", y_from="center", mirror="none") | kw

    return dict(
        parameters=p,
        features=[
            feature(
                "boss", "inset", "row", x_from="left", mirror="x", diameter="outer", height="height"
            ),
            feature(
                "compound", 0, "entry", diameter="bore", angle="angle", tilt="tilt", mirror="y"
            ),
            feature("boss_hole", "offset", 0, parent=1, diameter="bore"),
            feature("boss_pocket", "-offset", 0, parent=1, diameter="bore", recess="recess"),
        ],
        edits=[
            dict(angle=-20, tilt=15),
            dict(height=6, width=200, offset=8),
            dict(thickness=21, bore=8),
        ],
    )


class FrameGeometry(unittest.TestCase):
    def test_location_and_direction(self):
        r = sample()
        graph = compile_graph(r)
        s = build(graph)[0]
        self.assertTrue(compare_shapes(s, oracle(r, {}))["ok"])
        for sign in (-1, 1):
            self.assertFalse(s.isInside((sign * 53, 15, 2)))
            self.assertTrue(s.isInside((sign * 67, 15, 18)))
            self.assertFalse(s.isInside((sign * 67, 15, 20)))
            self.assertFalse(s.isInside((7, sign * 40, 1)))
            self.assertTrue(s.isInside((0, sign * 34, 1)))
        # Distinguish X-then-Y from the reverse order using points near the ellipse boundary.
        patch = dict(angle=35, tilt=-35)
        a = math.radians(35)
        x, y = 15 * math.tan(a), 15 * math.tan(a) / math.cos(a)
        t = build(graph, patch)[0]
        self.assertFalse(t.isInside((x - 1.8, y + 34 + 1.8, 1)))
        self.assertTrue(t.isInside((y + 1.8, x + 34 - 1.8, 1)))
        self.assertTrue(compare_shapes(t, oracle(r, patch))["ok"])
        changed = build(graph, r["edits"][1])[0]
        for sign in (-1, 1):
            self.assertFalse(changed.isInside((sign * 62, 15, 2)))
            self.assertFalse(changed.isInside((sign * 78, 15, 14)))
            self.assertTrue(changed.isInside((sign * 78, 15, 12)))

    def test_guarded_dependencies(self):
        graph = compile_graph(sample())
        for patch in [
            dict(angle=36),
            dict(tilt=-36),
            dict(offset=1),
            dict(offset=14),
            dict(outer=20),
            dict(recess=28),
            dict(entry=61),
            dict(thickness=100),
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                resolve(graph, patch)
        for override in [
            dict(parent=0),
            dict(parent=True),
            dict(parent=2),
            dict(parent=4),
            dict(parent=1.0),
            dict(x_from="left"),
            dict(mirror="x"),
        ]:
            r = sample()
            r["features"][2].update(override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                compile_graph(r)
        r = sample()
        r["features"][1]["tilt"] = "offset"
        with self.assertRaisesRegex(ValueError, "angle cannot"):
            compile_graph(r)
        r = sample()
        r["features"][2]["x"] = "-offset"
        r["features"][3]["x"] = "offset"
        with self.assertRaisesRegex(ValueError, "dependencies differ"):
            restore_frames(graph, r["features"])

    def test_export_and_saved_edit(self):
        r = sample()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "part"
            self.assertTrue(export(r, folder)["ok"])
            program = import_cq.extract(folder / "part.py")
            native = import_fc.extract(folder / "part.FCStd", folder / "ref.brep")
            for graph in (program, native):
                self.assertEqual(graph["metadata"]["frame_features"], r["features"])
                self.assertEqual(graph["metadata"]["degrees"], ["angle", "tilt"])
                with self.assertRaises(ValueError):
                    resolve(graph, dict(offset=1))
                patch = r["edits"][1]
                self.assertTrue(compare_shapes(oracle(r, patch), build(graph, patch)[0])["ok"])
            launcher = Path(__file__).resolve().parents[1] / "scripts/freecad-python"
            changed = folder / "changed.FCStd"
            subprocess.run(
                [
                    launcher,
                    "-c",
                    "import FreeCAD as App,sys; d=App.openDocument(sys.argv[1]); d.Dimensions.Param_angle=-20; d.Dimensions.Param_tilt=15; d.recompute(); d.saveAs(sys.argv[2]); App.closeDocument(d.Name)",
                    folder / "part.FCStd",
                    changed,
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )
            recovered = import_fc.extract(changed, folder / "changed.brep")
            self.assertTrue(compare_shapes(oracle(r, r["edits"][0]), build(recovered)[0])["ok"])

    def test_child_only_round_trip(self):
        r = sample()
        del r["features"][1]
        for key in ("angle", "tilt", "entry"):
            del r["parameters"][key]
        r["edits"] = r["edits"][1:2]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "part"
            export(r, folder)
            for graph in (
                import_cq.extract(folder / "part.py"),
                import_fc.extract(folder / "part.FCStd", folder / "ref.brep"),
            ):
                self.assertEqual(graph["metadata"]["frame_features"], r["features"])
                self.assertTrue(
                    compare_shapes(oracle(r, r["edits"][0]), build(graph, r["edits"][0])[0])["ok"]
                )
