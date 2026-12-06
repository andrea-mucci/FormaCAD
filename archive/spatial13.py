"""Compile two bounded spatial descriptions and check edits in FreeCAD and CadQuery."""

import argparse
import json
from pathlib import Path
import re

from . import dialog10, phase1, roundtrip
from .fixtures import write_json, write_rows
from .hybrid_native import require

LOFT = "Loft diameters 42, 32 and 18 mm with rises 14 and 9 mm"
SWEEP = "Sweep a 4 mm diameter circle up 30 mm, bending 5 mm along X"
D = r"([0-9]+(?:\.[0-9]+)?)"
RULED = """part = (cq.Workplane("XY").circle(base / 2)
    .workplane(offset=lower).circle(waist / 2)
    .workplane(offset=upper).circle(top / 2).loft(ruled=True))
"""
BENT = """rail = cq.Workplane("XZ").spline([(0, 0), (bend / 5, height / 2), (bend, height)])
part = cq.Workplane("XY").circle(diameter / 2).sweep(rail)
"""


def parse(prompt):
    text = dialog10.clean(prompt)
    loft = re.fullmatch(rf"loft diameters {D}, *{D},? and {D} mm with rises {D} and {D} mm", text)
    sweep = re.fullmatch(
        rf"sweep a {D} mm diameter circle up {D} mm,? bending {D} mm along x", text
    )
    require(loft or sweep, "Try " + LOFT + " or " + SWEEP)
    keys = ("base", "waist", "top", "lower", "upper") if loft else ("diameter", "height", "bend")
    p = dict(zip(keys, map(float, (loft or sweep).groups()), strict=True))
    require(all(0.1 <= v <= 800 for v in p.values()), "Use dimensions from 0.1 to 800 mm.")
    if sweep:
        require(
            p["bend"] <= p["height"] / 3 and p["diameter"] <= p["height"] / 2,
            "Use a gentle bend and a narrower section.",
        )
    return p


def source(p):
    return (
        "import cadquery as cq\n"
        + "".join(f"{k} = {v!r}\n" for k, v in p.items())
        + (RULED if "base" in p else BENT)
        + "show_object(part)\n"
    )


def reference(p):
    import cadquery as cq

    if "base" in p:

        def segment(a, b, h, z):
            origin = (0, 0, z)
            return (
                cq.Solid.makeCylinder(a / 2, h, origin)
                if a == b
                else cq.Solid.makeCone(a / 2, b / 2, h, origin)
            )

        return segment(p["base"], p["waist"], p["lower"], 0).fuse(
            segment(p["waist"], p["top"], p["upper"], p["lower"])
        )
    # The sweep reference shares OCCT's pipe algorithm. Construct its rail
    # directly in world coordinates, independently of the generated program.
    b, h = p["bend"], p["height"]
    rail = cq.Edge.makeSpline([cq.Vector(*v) for v in [(0, 0, 0), (b / 5, 0, h / 2), (b, 0, h)]])
    section = cq.Wire.makeCircle(p["diameter"] / 2, (0, 0, 0), (0, 0, 1))
    return cq.Solid.sweep(section, [], cq.Wire.assembleEdges([rail]), True, False)


def export(prompt, root):
    p = parse(prompt)
    root.mkdir(parents=True)
    (root / "source.py").write_text(source(p))
    states = []
    for i, edit in enumerate([{}, *[{k: v * 1.05} for k, v in p.items()]]):
        shape = reference(p | edit)
        require(
            shape.isValid() and len(shape.Solids()) == 1 and shape.Volume() > 0,
            "Invalid reference.",
        )
        name = f"reference-{i}.brep"
        shape.exportBrep(str(root / name))
        states.append(dict(set=edit, reference=name))
    specs = [dict(source="source.py", reference=states[0]["reference"], edits=states[1:])]
    write_rows(root / "manifest.jsonl", specs)
    result = phase1.run(specs, root.resolve(), root.resolve() / "converted", timeout=240)
    require(result["grades"] == {"A": 1}, "Conversion failed. See converted/records.jsonl.")
    report = roundtrip.verify(root.resolve()) | dict(prompt=prompt, parameters=p)
    write_json(root / "verification.json", report)
    require(
        report["comparisons_passed"] == 2 * len(states),
        "A native reimport failed. See verification.json.",
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(export(a.prompt, a.output), indent=2))
