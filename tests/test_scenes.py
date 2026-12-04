import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cadquery as cq
from cadbench.design import compare_shapes
from cadbench.phase1 import ROOT, read_shape
from cadbench.scene_benchmark import scene_check
from cadbench.scenes import convert, cq_scene, rigid

DEMO = ROOT / "examples/scenes/paired_blocks.py"


class SceneTests(unittest.TestCase):
    def test_shared_parameters_and_off_origin_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scene"
            scene = convert(DEMO, out)
            self.assertEqual(scene["parts"][0]["target"], scene["parts"][1]["target"])
            pairs = json.loads((out / "native.json").read_text())["links"]
            subprocess.run(
                [
                    ROOT / "scripts/freecad-python",
                    "-",
                    out / "scene.FCStd",
                    out / "edited.step",
                    *pairs,
                ],
                input="""import FreeCAD as App, Part,sys
doc=App.openDocument(sys.argv[1])
doc.Dimensions.Param_width=16
doc.recompute()
Part.makeCompound([doc.getObject(k).Shape for k in sys.argv[3:]]).exportStep(sys.argv[2])
""",
                text=True,
                check=True,
                timeout=60,
            )
            for file, w in [("nominal.step", 12), ("edited.step", 16)]:
                block = cq.Workplane("XY").box(w, 4, 3).val()
                refs = [
                    block,
                    block.rotate((1, 0, 0), (1, 0, 1), 90).translate((20, 0, 2)),
                    cq.Workplane("XY").box(3, 3, w / 2).val().translate((0, 10, 0)),
                ]
                for ref, shape in zip(refs, read_shape(out / file).Solids(), strict=True):
                    self.assertTrue(compare_shapes(ref, shape)["ok"])

    def test_reject_incomplete_or_dynamic_displays(self):
        src = DEMO.read_text()
        for text in [
            src + 'open("ignored")',
            src.replace("(1, 0, 1)", "(1, 0, 0)"),
            src.rsplit("show_object", 1)[0],
            src.replace("20, 0, 2", "fn(), 0, 2"),
        ]:
            with self.assertRaises(ValueError):
                cq_scene(text.encode())

    def test_plane_recheck_rejects_displacement(self):
        a = cq.Solid.makeBox(100, 10, 10)
        fake = dict(
            ok=False,
            error="absolute bounding box mismatch",
            reference_cylinders=[],
            candidate_cylinders=[],
            reference={"bounds_mm": [0, 0, 0, 100, 10, 10]},
            candidate={"bounds_mm": [0, 0, 0, 100, 10, 10]},
            max_bound_error_mm=0.001,
        )
        with patch("cadbench.design.compare_shapes", side_effect=lambda *_: dict(fake)):
            self.assertTrue(scene_check(a, a)["ok"])
            self.assertFalse(scene_check(a, a.translate((0.00002, 0, 0)))["ok"])

    def test_flat_link_pose_and_scaled_link_rejection(self):
        def obj(name, content):
            return f'<Object name="{name}"><Properties>{content}</Properties></Object>'

        def prop(name, content):
            return f'<Property name="{name}">{content}</Property>'

        frame = '<PropertyPlacement Px="2" Py="3" Pz="4" Q0="0" Q1="0" Q2="0" Q3="1"/>'
        group = '<LinkList><Link value="A"/><Link value="B"/></LinkList>'
        objects = {
            "Root": "App::Part",
            "A": "App::Link",
            "B": "App::Link",
            "Definition": "Part::Feature",
        }
        types = "".join(f'<Object name="{n}" type="{t}"/>' for n, t in objects.items())
        data = obj("Root", prop("Placement", frame) + prop("Group", group)) + obj(
            "Definition", prop("Shape", '<Part file="shape.brp"/>')
        )
        data += "".join(
            obj(
                n,
                prop("LinkPlacement", frame)
                + prop("LinkedObject", '<XLink name="Definition"/>')
                + prop("Scale", '<Float value="1"/>'),
            )
            for n in ("A", "B")
        )
        xml = f"<Document><Objects>{types}</Objects><ObjectData>{data}</ObjectData></Document>"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for scale in (1, 2):
                with ZipFile(out / "doc.FCStd", "w") as z:
                    z.writestr(
                        "Document.xml", xml.replace('Float value="1"', f'Float value="{scale}"')
                    )
                    z.writestr("shape.brp", b"parser fixture")
                if scale == 1:
                    scene = rigid(out / "doc.FCStd", out)
                    self.assertEqual(scene["root_xyz"], [2, 3, 4])
                    self.assertEqual(len(scene["parts"]), 2)
                else:
                    with self.assertRaisesRegex(ValueError, "scaled link"):
                        rigid(out / "doc.FCStd", out)
