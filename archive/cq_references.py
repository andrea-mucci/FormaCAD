"""Hand-authored CadQuery reference solids for the additional pinned examples.

Only reviewed API calls in this module run. Input scripts are read for hashes and
parsed by the static importer. Reference shapes use the native high-level modeling
operations rather than the importer's equivalent boxes and cylinder Booleans.
"""

import hashlib
import json
import math
from pathlib import Path

from .phase1 import ROOT
from .upstream_pilot import REVISION

# One independent scalar edit at a time. sizeN denotes a promoted literal.
CASES = {
    3: ("length", 80),
    4: ("rectangle_width", 13),
    6: ("circle_radius", 3),
    7: ("plate_radius", 2),
    9: ("t", 1),
    11: ("size1", 0.25),
    13: ("size1", 3),
    20: ("size3", 0.5),
    21: ("size1", 1),
}


def reference(number, v):
    import cadquery as cq

    pi = math.pi
    wp = cq.Workplane("XY")
    if number == 3:
        shape = (
            wp.box(v, 100, 10)
            .faces(">Z")
            .workplane()
            .hole(22)
            .faces(">Z")
            .workplane()
            .rect(v - 12, 88, forConstruction=True)
            .vertices()
            .cboreHole(2.4, 4.4, 2.1)
            .edges("|Z")
            .fillet(2)
        )
        volume = 10 * (100 * v - (4 - pi) * 4 - pi * 121) - 4 * pi * (2.1 * 2.2**2 + 7.9 * 1.2**2)
    elif number == 4:
        shape = wp.circle(50).rect(v, 19).extrude(13)
        volume = 13 * (pi * 2500 - v * 19)
    elif number == 6:
        shape = (
            wp.circle(v).center(1.5, 0).rect(0.5, 0.5).center(-1.5, 1.5).circle(0.25).extrude(0.25)
        )
        volume = 0.25 * (pi * (v * v - 0.25**2) - 0.25)
    elif number == 7:
        shape = (
            wp.circle(v)
            .pushPoints([(1.5, 0), (0, 1.5), (-1.5, 0), (0, -1.5)])
            .circle(0.25)
            .extrude(0.125)
        )
        volume = 0.125 * pi * (v * v - 4 * 0.25**2)
    elif number == 9:
        shape = (
            wp.polyline(
                [
                    (0, 10),
                    (10, 10),
                    (10, 10 - v),
                    (v / 2, 10 - v),
                    (v / 2, v - 10),
                    (10, v - 10),
                    (10, -10),
                    (0, -10),
                ]
            )
            .mirrorY()
            .extrude(100)
        )
        volume = 100 * (40 * v + (20 - 2 * v) * v)
    elif number == 11:
        shape = wp.hLine(1).vLine(0.5).hLine(-0.25).vLine(-0.25).hLineTo(0).mirrorY().extrude(v)
        volume = v * (2 * 0.5 - 1.5 * 0.25)
    elif number == 13:
        shape = (
            wp.box(v, 2, 0.5)
            .faces(">Z")
            .vertices("<XY")
            .workplane(centerOption="CenterOfMass")
            .circle(1)
            .cutThruAll()
        )
        volume = 0.5 * (2 * v - pi / 4)
    elif number == 20:
        shape = wp.box(3, 3, v).edges("|Z").fillet(0.125)
        volume = v * (9 - (4 - pi) * 0.125**2)
    elif number == 21:
        shape = (
            wp.box(v, 1, 1)
            .faces(">Z")
            .workplane()
            .circle(0.25)
            .cutThruAll()
            .faces(">Y")
            .workplane(-0.5)
            .split(keepTop=True)
        )
        volume = 0.5 * (v - pi * 0.25**2)
    else:
        raise ValueError("unknown reference")
    solid = shape.val()
    if (
        not solid.isValid()
        or len(solid.Solids()) != 1
        or not math.isclose(solid.Volume(), volume, rel_tol=1e-7)
    ):
        raise ValueError(f"invalid reference {number}, expected {volume}, got {solid.Volume()}")
    return solid


def cases(examples: Path, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    inventory = [
        json.loads(line)
        for line in (ROOT / "results/sources/inventory.jsonl").read_text().splitlines()
    ]
    result = []
    for number, (key, base) in CASES.items():
        (entry,) = [
            e
            for e in inventory
            if e["source"] == "cadquery" and e["path"].startswith(f"Ex{number:03d}_")
        ]
        source = examples / entry["path"]
        with source.open("rb") as f:
            data = f.read(entry["bytes"] + 1)
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"inventory mismatch for {source.name}")
        copy = root / source.name
        copy.write_bytes(data)

        def save(v, suffix):
            path = root / f"{source.stem}{suffix}.brep"
            reference(number, v).exportBrep(str(path))
            return str(path.resolve())

        edits = [
            {"set": {key: base * factor}, "reference": save(base * factor, f"-edit-{i}")}
            for i, factor in enumerate((1.25, 1.5))
        ]
        result.append(
            dict(
                source=str(copy.resolve()), revision=REVISION, edits=edits, reference=save(base, "")
            )
        )
    return result
