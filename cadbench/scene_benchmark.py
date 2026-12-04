"""Paired, component-by-component scene checks in source coordinates."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ASSEMBLY = "share/examples/AssemblyExample.FCStd"
ASSEMBLY_SHA = "fef362c529aae88cb32905ac7dda5d056832a22aa13cf4089ec9f0da773efcb2"
DISPLAYS = {
    23: [
        ("defaultSweep", (0, 0, 0)),
        ("frenetShell", (5, 0, 0)),
        ("defaultRect", (10, 0, 0)),
        ("plineSweep", (0, 0, 0)),
        ("arcSweep", (20, 0, 0)),
    ],
    24: [
        ("defaultSweep", (0, 0, 0)),
        ("circletorectSweep", (0, 5, 0)),
        ("recttocircleSweep", (0, 10, 0)),
        ("specialSweep", (0, 15, 0)),
        ("arcSweep", (0, -5, 0)),
    ],
}


def native_refs(source, out):
    import FreeCAD as App
    import Assembly  # noqa: F401

    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ASSEMBLY_SHA:
        raise ValueError("unreviewed assembly")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reviewed.FCStd"
        path.write_bytes(raw)
        doc = App.openDocument(str(path))
        try:
            links = [o for o in doc.Objects if o.TypeId == "App::Link"]
            if len(links) != 13:
                raise ValueError("incomplete reference")
            for i, o in enumerate(links):
                o.Shape.exportBrep(str(out / f"ref-{i}.brep"))
            (out / "names.json").write_text(json.dumps([o.Name for o in links]))
        finally:
            App.closeDocument(doc.Name)


def references(key, out, resize):
    import cadquery as cq
    from cadquery.selectors import AreaNthSelector
    from .phase1 import read_shape
    from .sweeps_refs import reference

    def w():
        return cq.Workplane("XY")

    if key == ASSEMBLY:
        return [
            (name, read_shape(out / f"ref-{i}.brep"))
            for i, name in enumerate(json.loads((out / "names.json").read_text()))
        ]
    n = int(key[2:5])
    if n in DISPLAYS:
        return [
            (name, reference(n, name, 0.95 if resize and i == 0 else 1).translate(delta))
            for i, (name, delta) in enumerate(DISPLAYS[n])
        ]
    if n == 14:
        box = cq.Workplane("front").box(3 + int(resize), 2, 0.5)
        shape = box.faces("<X").workplane(offset=0.75).circle(1).extrude(0.5).val()
        block, disc = sorted(shape.Solids(), key=lambda s: -s.Center().x)
        return [("Box", block), ("Disc", disc)]
    if n != 26:
        raise ValueError("unknown reference")
    width = 20 + int(resize)
    bottom = (
        w()
        .rect(width, 20)
        .extrude(10)
        .edges("|Z or <Z")
        .fillet(2)
        .faces(">Z")
        .shell(2)
        .faces(">Z")
        .wires(AreaNthSelector(-1))
        .toPending()
        .workplane()
        .offset2D(-1)
        .extrude(1)
        .faces(">Z[-2]")
        .wires(AreaNthSelector(0))
        .toPending()
        .workplane()
        .cutBlind(2)
    )
    top = (
        w()
        .move(25)
        .rect(width, 20)
        .extrude(5)
        .edges("|Z or >Z")
        .fillet(2)
        .faces("<Z")
        .shell(2)
        .faces("<Z")
        .wires(AreaNthSelector(-1))
        .toPending()
        .workplane()
        .offset2D(-1)
        .cutBlind(-1)
    )
    return [("Bottom", bottom.val()), ("Lid", top.val())]


def scene_check(target, shape):
    """Resolve inconsistent spline extrema by measuring both solids against six planes."""
    import math
    import cadquery as cq
    from .design import compare_shapes
    from .geometry import MM, compare, _near

    check = compare_shapes(target, shape)
    if check["error"] != "absolute bounding box mismatch":
        return check
    # The bounds message can mask other failures. Require Boolean and cylinder checks again.
    left, right = check["reference_cylinders"], check["candidate_cylinders"]
    if len(left) != len(right) or any(
        not any(_near(x, y) for y in b) for a, b in [(left, right), (right, left)] for x in a
    ):
        return check
    if not compare(target, shape)["ok"]:
        return check
    radius = 2 + 2 * max(abs(v) for k in ("reference", "candidate") for v in check[k]["bounds_mm"])
    cage = cq.Solid.makeBox(2 * radius, 2 * radius, 2 * radius, (-radius,) * 3)
    distances = [(target.distance(f), shape.distance(f)) for f in cage.Faces()]
    if len(distances) != 6 or not all(
        math.isfinite(v) and v > 0 for pair in distances for v in pair
    ):
        return check
    delta = max(abs(a - b) for a, b in distances)
    if delta <= MM:
        check.update(
            ok=True,
            status="pass",
            error=None,
            extrema=dict(
                original_box_delta_mm=check["max_bound_error_mm"], plane_distances_mm=distances
            ),
            max_bound_error_mm=delta,
        )
    return check


def verify(key, out):
    from .phase1 import read_shape, fingerprint

    scene = json.loads((out / "scene.json").read_text())
    checks = []
    states = ["nominal", "move"] + ([] if key == ASSEMBLY else ["resize"])
    for state in states:
        refs = references(key, out, state == "resize")
        if [n for n, _ in refs] != [p["name"] for p in scene["parts"]]:
            raise ValueError("component identity mismatch")
        solids = read_shape(out / (state + ".step")).Solids()
        if len(solids) != len(refs):
            raise ValueError("missing or extra STEP solid")
        for i, ((name, target), step) in enumerate(zip(refs, solids, strict=True)):
            if state == "move" and i == 0:
                target = target.translate((7, -3, 2))
            for kind, shape in [("native", read_shape(out / f"{state}-{i}.brep")), ("step", step)]:
                check = scene_check(target, shape)
                if not check["ok"]:
                    raise ValueError(
                        (
                            key,
                            name,
                            state,
                            kind,
                            check["error"],
                            check["max_bound_error_mm"],
                            check["relative_difference"],
                        )
                    )
                checks.append(
                    dict(
                        state=state,
                        component=name,
                        format=kind,
                        extrema=check.get("extrema"),
                        relative_difference=check["relative_difference"],
                        max_bound_error_mm=check["max_bound_error_mm"],
                    )
                )
    return dict(
        path=key,
        sha256=scene["sha256"],
        kind=scene["kind"],
        components=len(refs),
        states=states,
        checks=checks,
        native_sha256=fingerprint(out / "scene.FCStd"),
        step_sha256=fingerprint(out / "nominal.step"),
        training_approved=False,
    )


def benchmark(fc, cq, out):
    from .scenes import convert
    from .fixtures import write_json
    from .phase1 import fingerprint

    inventory = json.loads((ROOT / "results/phase1-spatial/coverage.json").read_text())
    rows = []
    out.mkdir(parents=True, exist_ok=False)
    for r in inventory["records"]:
        key = r["path"]
        if key != ASSEMBLY and not key.startswith(("Ex014_", "Ex023_", "Ex024_", "Ex026_")):
            continue
        source = (fc if key == ASSEMBLY else cq) / key
        if r["status"] != "rejected" or fingerprint(source) != r["sha256"]:
            raise ValueError("changed source")
        folder = out / Path(key).stem
        convert(source, folder, probe=True)
        if key == ASSEMBLY:
            subprocess.run(
                [
                    ROOT / "scripts/freecad-python",
                    Path(__file__).resolve(),
                    "--native",
                    source.resolve(),
                    folder.resolve(),
                ],
                check=True,
                timeout=120,
            )
        rows.append(verify(key, folder))
        print(key, len(rows[-1]["checks"]), flush=True)
    if len(rows) != 5:
        raise ValueError("incomplete scene benchmark")
    write_json(
        out / "report.json",
        dict(
            inventory_sha256=inventory["inventory_sha256"],
            scope="Five selected previously rejected multi-body files. World-frame geometry at saved placements and synthetic edits. No joint recovery or single-part grades.",
            records=rows,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("freecad", "cadquery", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    benchmark(a.freecad, a.cadquery, a.output)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--native"]:
        native_refs(*map(Path, sys.argv[2:]))
    else:
        main()
