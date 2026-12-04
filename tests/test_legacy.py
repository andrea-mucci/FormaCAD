from pathlib import Path
import json
import tempfile
import unittest
from zipfile import ZipFile
import cadquery as cq
from cadbench.fixtures import write_rows
from cadbench.import_fc import extract
from cadbench.legacy import match_edges
from cadbench.phase1 import run
from cadbench.roundtrip import verify


def prop(name, text):
    return f'<Property name="{name}">{text}</Property>'


def ring(hole, z, support):
    placement = prop(
        "Placement", f'<PropertyPlacement Px="0" Py="0" Pz="{z}" Q0="0" Q1="0" Q2="0" Q3="1"/>'
    )
    link = prop("Support", f'<LinkSub value="{support}"/>')
    geometry = f'<Geometry type="Part::GeomCircle"><Circle CenterX="0" CenterY="0" CenterZ="0" NormalZ="1" Radius="{hole}"/></Geometry>'
    return (
        placement
        + link
        + prop("Geometry", "<GeometryList>" + geometry + "</GeometryList>")
        + prop("Constraints", "<ConstraintList/>")
    )


def history(parent="Pad"):
    def feature(sk, length, file):
        return (
            prop("Sketch", f'<Link value="{sk}"/>')
            + prop("Length", f'<Float value="{length}"/>')
            + prop("Shape", f'<Part file="{file}"/>')
        )

    # Reverse the declaration and storage order. Dependency links determine the history.
    rows = [
        (
            "Chamfer",
            "PartDesign::Chamfer",
            prop("Base", '<LinkSub value="Pocket"><Sub value="Face3"/></LinkSub>')
            + prop("Size", '<Float value="0.4"/>')
            + prop("Shape", '<Part file="final.brp"/>'),
        ),
        ("Pocket", "PartDesign::Pocket", feature("Hole", 2, "cut.brp")),
        ("Hole", "Sketcher::SketchObject", ring(2, 6, parent)),
        ("Pad", "PartDesign::Pad", feature("Disc", 6, "pad.brp")),
        ("Disc", "Sketcher::SketchObject", ring(6, 0, "")),
    ]
    types = "".join(f'<Object name="{n}" type="{t}"/>' for n, t, _ in rows)
    data = "".join(f'<Object name="{n}"><Properties>{p}</Properties></Object>' for n, _, p in rows)
    return f"<Document><Objects>{types}</Objects><ObjectData>{data}</ObjectData></Document>"


def make(root, parent="Pad"):
    base = cq.Solid.makeCylinder(6, 6)

    def pocket(depth):
        return base.cut(cq.Solid.makeCylinder(2, depth, (0, 0, 6 - depth)))

    cut = pocket(2)
    top = cq.Workplane(obj=cut).faces(">Z").val()
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopTools import TopTools_IndexedMapOfShape

    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(cut.wrapped, TopAbs_FACE, faces)
    index = faces.FindIndex(top.wrapped)

    def finished(d):
        return cq.Workplane(obj=pocket(d)).faces(">Z").edges().chamfer(0.4).val()

    finished(3).exportBrep(str(root / "edited.brep"))
    with ZipFile(root / "old.FCStd", "w") as z:
        z.writestr("Document.xml", history(parent).replace("Face3", f"Face{index}"))
        for file, shape in [("cut.brp", cut), ("final.brp", finished(2))]:
            shape.exportBrep(str(root / file))
            z.write(root / file, file)


class LegacyTests(unittest.TestCase):
    def test_classic_dependencies_and_edited_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make(root)
            specs = [
                dict(
                    source="old.FCStd",
                    edits=[dict(set={"Pocket_Length": 3}, reference="edited.brep")],
                )
            ]
            write_rows(root / "manifest.jsonl", specs)
            out = root / "converted"
            result = run(specs, root, out)
            self.assertEqual(result["grades"], {"B": 1}, (out / "records.jsonl").read_text())
            graph = json.loads((out / "00000/design.json").read_text())
            self.assertEqual(graph["metadata"]["feature_order"], ["Pad", "Pocket", "Chamfer"])
            self.assertTrue(graph["metadata"]["classic_chain"])
            self.assertEqual(verify(root)["comparisons_passed"], 4)

    def test_disconnected_chain_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make(root, "")
            with self.assertRaisesRegex(ValueError, "disconnected"):
                extract(root / "old.FCStd", root / "reference.brep")

    def test_ambiguous_or_missing_finish_selection(self):
        box = [0, 0, 0, 1, 1, 1]
        edge = [0, 0, 0, 0, 0, 1]
        for options in [[edge, edge], [box], []]:
            with self.assertRaises(ValueError):
                match_edges([edge], box, options)
