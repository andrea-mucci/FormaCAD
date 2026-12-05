"""Synthetic full-mesh demonstrations with reopened STEP overlap and optional offline viewer."""

import argparse
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np

from . import loft19, loft19_eval as scan, recovery23, sections20
from .organic16 import write

NAMES = {
    "handle": (
        "Loop handle",
        "A transverse oval opening splits the middle slices. Compare the smooth arch with the stepped inner surface.",
    ),
    "fork": (
        "Branching cradle",
        "One base divides into two rounded uprights. Turn the part to inspect the open slot.",
    ),
    "holder": (
        "Three wells",
        "Three blind pockets share a floor. Look from above to check that each opening survived.",
    ),
    "cup": (
        "Leaning cup",
        "A sloping hollow body gives the continuous loft a chance to follow the wall between sections.",
    ),
}


def fixture(key):
    if key == "cup":
        return scan.fixture("cup")
    if key == "handle":
        blank = cq.Workplane("XY").box(54, 12, 40).edges("|Y").fillet(13)
        opening = cq.Workplane("XZ").ellipse(18, 13).extrude(20, both=True)
        shape = blank.cut(opening)
    elif key == "fork":
        blank = cq.Workplane("XY").box(48, 16, 46).edges("|Y").fillet(7)
        slot = cq.Workplane("XZ").moveTo(0, 19).rect(22, 42).extrude(20, both=True)
        root = cq.Workplane("XZ").moveTo(0, -2).circle(11).extrude(20, both=True)
        shape = blank.cut(slot.union(root))
    elif key == "holder":
        shape = cq.Workplane("XY").box(64, 25, 21).edges("|Z").fillet(8)
        shape = shape.faces(">Z").workplane().pushPoints([(-20, 0), (0, 0), (20, 0)]).hole(14, 16)
    else:
        raise ValueError("unknown fixture")
    return np.round(scan.triangles(shape.val()), 9)


def save_obj(path, tri):
    points, idx = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    with path.open("x") as f:
        np.savetxt(f, points, fmt="v %.17g %.17g %.17g")
        np.savetxt(f, idx.reshape(-1, 3) + 1, fmt="f %d %d %d")


def run(root):
    root.mkdir(parents=True)
    cases = {}
    for key in NAMES:
        path = root / f"{key}.obj"
        save_obj(path, fixture(key))
        tri = loft19.read(path)
        report, meshes = recovery23.recover(tri, root / key)
        audit = scan.compare(tri, meshes, 96) if meshes else {}
        chosen = report["candidate"]
        cases[key] = dict(
            candidate=chosen,
            source_genus=report["source_genus"],
            audit=audit,
            iou=audit[chosen]["iou"] if chosen else 0.0,
        )
    result = dict(
        scope="Constructed full-mesh demonstrations. Questions count as zero.",
        selection_resolution=64,
        audit_resolution=96,
        cases=cases,
        proposed=sum(r["candidate"] is not None for r in cases.values()),
        mean_iou=float(np.mean([r["iou"] for r in cases.values()])),
    )
    write(root / "summary.json", result)
    return result


def render(root, output):
    rows = json.loads((root / "summary.json").read_text())["cases"]
    examples = []
    for key, (name, note) in NAMES.items():
        row = rows[key]
        method = row["candidate"]
        tri = loft19.read(root / f"{key}.obj")
        cad = np.empty((0, 3, 3))
        if method:
            folder = root / key / method
            cad = (
                sections20.world(folder)
                if method == "loft"
                else scan.triangles(cq.importers.importStep(str(folder / "part.step")).val())
            )
        examples.append(
            dict(
                name=name, note=note, source=tri.round(5).tolist(), cad=cad.round(5).tolist(), **row
            )
        )
    template = (Path(__file__).resolve().parents[1] / "scripts/demo23.html").read_text()
    with output.open("x", encoding="utf-8") as f:
        f.write(
            template.replace(
                "/*DATA*/", json.dumps(examples, allow_nan=False).replace("<", r"\u003c")
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--html", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    print(json.dumps(run(args.output), indent=2))
    if args.html:
        render(args.output, args.html)
