"""Independent connected operands, a reflected copy and a compound cutting tool."""

from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import cadquery as cq

from cadbench import mixed
from cadbench.fixtures import write_rows
from cadbench.import_fc import extract
from cadbench.phase1 import run
from cadbench.roundtrip import verify
from tests.test_legacy import prop, ring


def placement(x=0, y=0, z=0):
    return prop(
        "Placement", f'<PropertyPlacement Px="{x}" Py="{y}" Pz="{z}" Q0="0" Q1="0" Q2="0" Q3="1"/>'
    )


def links(key, *values):
    return prop(
        key,
        f'<LinkList count="{len(values)}">'
        + "".join(f'<Link value="{v}"/>' for v in values)
        + "</LinkList>",
    )


def link(key, value):
    return prop(key, f'<Link value="{value}"/>')


def scalar(key, value):
    return prop(key, f'<Float value="{value}"/>')


def vector(key, x, y, z):
    return prop(key, f'<PropertyVector valueX="{x}" valueY="{y}" valueZ="{z}"/>')


def xml(rows):
    decl = "".join(f'<Object name="{n}" type="{t}"/>' for n, t, p in reversed(rows))
    data = "".join(f'<Object name="{n}"><Properties>{p}</Properties></Object>' for n, t, p in rows)
    return f"<Document><Objects>{decl}</Objects><ObjectData>{data}</ObjectData></Document>"


def history():
    return [
        (
            "Plate",
            "Part::Box",
            placement(-8, -4, 0) + scalar("Length", 16) + scalar("Width", 8) + scalar("Height", 2),
        ),
        ("Circle", "Sketcher::SketchObject", ring(3, 2, "").replace('Px="0"', 'Px="-4"')),
        ("Boss", "PartDesign::Pad", link("Sketch", "Circle") + scalar("Length", 2)),
        (
            "Other",
            "Part::Mirroring",
            placement()
            + link("Source", "Boss")
            + vector("Base", 0, 0, 0)
            + vector("Normal", 1, 0, 0),
        ),
        ("Stock", "Part::MultiFuse", placement() + links("Shapes", "Plate", "Boss", "Other")),
        (
            "Hole",
            "Part::Cylinder",
            placement(-4, 0, -1) + scalar("Radius", 1) + scalar("Height", 8),
        ),
        (
            "Tool",
            "Part::Mirroring",
            placement()
            + link("Source", "Hole")
            + vector("Base", 0, 0, 0)
            + vector("Normal", 1, 0, 0),
        ),
        ("Tools", "Part::Compound", placement() + links("Links", "Hole", "Tool")),
        (
            "Result",
            "Part::Cut",
            placement()
            + link("Base", "Stock")
            + link("Tool", "Tools")
            + prop("Shape", '<Part file="final.brp"/>'),
        ),
    ]


def reference(height):
    stock = cq.Workplane("XY").box(16, 8, 2, centered=(True, True, False))
    centers = [(-4, 0), (4, 0)]
    return (
        stock.faces(">Z")
        .workplane()
        .pushPoints(centers)
        .circle(3)
        .extrude(height)
        .faces(">Z")
        .workplane()
        .pushPoints(centers)
        .hole(2)
        .val()
    )


def archive(root, rows):
    source = root / "input.FCStd"
    reference(2).exportBrep(str(root / "final.brep"))
    with ZipFile(source, "w") as z:
        z.writestr("Document.xml", xml(rows))
        z.write(root / "final.brep", "final.brp")
    return source


class MixedTests(unittest.TestCase):
    def test_shared_operands_and_edited_reimports(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            archive(root, history())
            reference(3).exportBrep(str(root / "edit.brep"))
            specs = [
                dict(
                    source="input.FCStd",
                    edits=[dict(set={"Boss_Length": 3}, reference="edit.brep")],
                )
            ]
            write_rows(root / "manifest.jsonl", specs)
            out = root / "converted"
            result = run(specs, root, out)
            self.assertEqual(result["grades"], {"B": 1}, (out / "records.jsonl").read_text())
            replay = verify(root)
            self.assertEqual(replay["comparisons_passed"], 4, replay)

    def test_rejects_missing_disconnected_or_cyclic_branches(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for rows in [
                history()[1:],
                history() + [("Extra", *history()[0][1:])],
                history()[:-1]
                + [
                    (
                        "Result",
                        "Part::Cut",
                        placement() + link("Base", "Result") + link("Tool", "Tools"),
                    )
                ],
            ]:
                with self.assertRaises(ValueError):
                    extract(archive(root, rows), root / "saved.brep")

    def test_only_closed_planar_analytic_wires(self):
        wire = cq.Workplane("XY").moveTo(-2, 0).threePointArc((0, 2), (2, 0)).close().val()
        loop = mixed.wire_profile(wire)[0]
        self.assertEqual(sorted(map(len, loop[1:])), [2, 2, 4])
        for bad in [wire.translate((0, 0, 1)), cq.Solid.makeBox(1, 2, 3)]:
            with self.assertRaises(ValueError):
                mixed.wire_profile(bad)

    def test_cached_planar_profile_and_groove(self):
        # A square plate with its middle layer turned down to a circular waist.
        # The reference uses independent stacked primitives, with no revolution.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def stack(h):
                lower = cq.Solid.makeBox(8, 8, 1, (-4, -4, 0))
                upper = cq.Solid.makeBox(8, 8, h - 2, (-4, -4, 2))
                return lower.fuse(cq.Solid.makeCylinder(3, 1, (0, 0, 1)), upper)

            stack(4).exportBrep(str(root / "final.brep"))
            stack(5).exportBrep(str(root / "edit.brep"))
            cq.Workplane("XY").rect(8, 8).val().exportBrep(str(root / "outline.brep"))
            pts = [(3, 1), (7, 1), (7, 2), (3, 2), (3, 1)]
            curves = "".join(
                f'<Geometry type="Part::GeomLineSegment"><LineSegment StartX="{a}" StartY="{b}" StartZ="0" EndX="{c}" EndY="{e}" EndZ="0"/></Geometry>'
                for (a, b), (c, e) in zip(pts, pts[1:])
            )
            radial = (
                placement()
                .replace('Q0="0"', 'Q0="0.7071067811865476"')
                .replace('Q3="1"', 'Q3="0.7071067811865476"')
            )
            rows = [
                ("Outline", mixed.WIRE, placement() + prop("Shape", '<Part file="outline.brep"/>')),
                (
                    "Pad",
                    mixed.PAD,
                    prop("Profile", '<LinkSub value="Outline"/>') + scalar("Length", 4),
                ),
                (
                    "Section",
                    mixed.SK,
                    radial + prop("Geometry", "<GeometryList>" + curves + "</GeometryList>"),
                ),
                (
                    "Groove",
                    mixed.GROOVE,
                    link("BaseFeature", "Pad")
                    + prop("Profile", '<LinkSub value="Section"/>')
                    + vector("Base", 0, 0, 0)
                    + vector("Axis", 0, 0, 1)
                    + scalar("Angle", 360),
                ),
                (
                    "Body",
                    mixed.BODY,
                    placement()
                    + links("Group", "Outline", "Pad", "Section", "Groove")
                    + link("Tip", "Groove")
                    + prop("Shape", '<Part file="final.brep"/>'),
                ),
            ]
            with ZipFile(root / "input.FCStd", "w") as z:
                z.writestr("Document.xml", xml(rows))
                for name in ["outline.brep", "final.brep"]:
                    z.write(root / name, name)
            graph = extract(root / "input.FCStd", root / "saved.brep")
            self.assertEqual(graph["metadata"]["cached_planar_profiles"], ["Outline"])
            specs = [
                dict(
                    source="input.FCStd", edits=[dict(set={"Pad_Length": 5}, reference="edit.brep")]
                )
            ]
            write_rows(root / "manifest.jsonl", specs)
            out = root / "converted"
            result = run(specs, root, out)
            self.assertEqual(result["grades"], {"B": 1}, (out / "records.jsonl").read_text())
            replay = verify(root)
            self.assertEqual(replay["comparisons_passed"], 4, replay)
