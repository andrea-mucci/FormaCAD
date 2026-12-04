"""Exercise all six outside finish choices against independent cross-section constructions."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from . import finish4, import_cq, import_fc, unified_geometry as u
from .design import build, compare_shapes
from .hybrid_native import require
from .phase1 import read_shape

PHRASES = [
    ("fillet", "vertical", "Round the four outside vertical edges to radius 2 mm."),
    ("chamfer", "vertical", "Apply a 0.2 cm chamfer to all four vertical edges."),
    ("fillet", "top", "Use a 2 mm fillet around the top perimeter."),
    ("chamfer", "top", "Chamfer the top exterior edges by 2 mm."),
    ("fillet", "bottom", "Fillet the bottom rim with a radius of 2 mm."),
    ("chamfer", "bottom", "Bevel the lower outer edges with a 2 mm setback."),
]
BODY = "Plate width 80 mm, depth 60 mm, thickness 9 mm. Through hole, single, center X -12 mm, center Y 8 mm, diameter 6 mm."
EDITS = [dict(finish_size=3.25), dict(width=100, thickness=12), dict(f1_diameter=9)]


def reference(kind, edges, edit):
    """Draw arcs or diagonals directly. Never invoke an edge finish on the reference."""
    import cadquery as cq

    p = dict(width=80, depth=60, thickness=9, finish_size=2, f1_diameter=6) | edit
    w, d, t, s = (p[k] for k in ("width", "depth", "thickness", "finish_size"))

    def section(plane, span, low, high):
        # Traverse the rectangle counterclockwise. Cut the same distance along
        # each neighboring axis, then connect endpoints directly or by quarter arc.
        corners = [(-span / 2, low), (span / 2, low), (span / 2, high), (-span / 2, high)]
        path = cq.Workplane(plane).moveTo(0, low)
        for i in (1, 2, 3, 0):
            x, y = corners[i]
            if edges == "vertical" or (edges == "top") == (y == high):

                def offset(point):
                    return tuple(s * ((a > b) - (a < b)) for a, b in zip(point, (x, y)))

                u, v = offset(corners[i - 1]), offset(corners[(i + 1) % 4])
                path = path.lineTo(x + u[0], y + u[1])
                end = x + v[0], y + v[1]
                f = 1 - math.sqrt(0.5)
                mid = x + f * (u[0] + v[0]), y + f * (u[1] + v[1])
                path = path.threePointArc(mid, end) if kind == "fillet" else path.lineTo(*end)
            else:
                path = path.lineTo(x, y)
        return path.close()

    if edges == "vertical":
        plate = section("XY", w, -d / 2, d / 2).extrude(t)
    else:
        a = section("XZ", w, 0, t).extrude(d, both=True)
        b = section("YZ", d, 0, t).extrude(w, both=True)
        plate = a.intersect(b)
    return plate.faces(">Z").workplane().pushPoints([(-12, 8)]).hole(p["f1_diameter"]).val()


def evaluate():
    from . import gen3

    model = gen3.load()
    rows = []
    with TemporaryDirectory() as tmp:
        for kind, edges, phrase in PHRASES:
            folder = Path(tmp) / (kind + "-" + edges)
            prompt = BODY + " " + phrase
            base, spec = finish4.split(prompt)
            require(
                (spec["kind"], spec["edges"], spec["size"]) == (kind, edges, 2),
                "Incorrect finish interpretation",
            )
            a = finish4.apply(model.inspect(base), spec)
            r = a["request"] | dict(edits=EDITS)
            result = u.export(r, folder)
            cq = import_cq.extract(folder / "part.py")
            fc = import_fc.extract(folder / "part.FCStd", folder / "ref.brep")
            require(
                all(g["metadata"]["plate_finish"] == r["finish"] for g in (cq, fc)),
                "Missing finish intent",
            )
            states = []
            for edit, check in zip([{}, *EDITS], result["checks"], strict=True):
                ref = reference(kind, edges, edit)
                outputs = dict(
                    step=read_shape(folder / check["step"]),
                    cadquery=build(cq, edit or None)[0],
                    freecad_graph=build(fc, edit or None)[0],
                )
                differences = {}
                for k, shape in outputs.items():
                    match = compare_shapes(ref, shape)
                    require(match["ok"], f"{kind} {edges} {edit} {k} mismatch")
                    differences[k] = match["relative_difference"]
                states.append(
                    dict(edit=edit, volume_mm3=ref.Volume(), relative_difference=differences)
                )
            rows.append(dict(prompt=prompt, request=r, states=states))
            print(kind, edges, len(states), flush=True)
    return dict(cases=len(rows), states=sum(len(r["states"]) for r in rows), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
