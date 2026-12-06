"""Reviewed reference constructions for the additional pinned CadQuery examples.

These use the high-level API directly. Incoming Python is read only for hashing.
"""

import hashlib
import json
import math
from pathlib import Path

from .phase1 import ROOT
from .upstream_pilot import REVISION

PATCHES = {
    5: [{"width": 2.3}, {"thickness": 0.4}],
    8: [{"width": 4}, {"polygon_dia": 0.85}],
    17: [{"size1": 2.4}, {"size4": 0.075}],
    19: [{"size7": 0.30}, {"size3": 0.7}],
    22: [{"rectangle_width": 12}, {"rectangle_length": 15}],
}


def reference(number, patch):
    import cadquery as cq

    wp = cq.Workplane("XY")
    pi = math.pi
    if number == 5:
        w = patch.get("width", 2)
        h = patch.get("thickness", 0.25)
        shape = (
            wp.lineTo(w, 0)
            .lineTo(w, 1)
            .threePointArc((1, 1.5), (0, 1))
            .sagittaArc((-0.5, 1), 0.2)
            .radiusArc((-0.7, -0.2), -1.5)
            .close()
            .extrude(h)
        )
        expected = None
    elif number == 8:
        w = patch.get("width", 3)
        d = patch.get("polygon_dia", 1)
        shape = wp.box(w, 4, 0.25).pushPoints([(0, 0.75), (0, -0.75)]).polygon(6, d).cutThruAll()
        expected = 0.25 * (4 * w - 2 * 3 * math.sqrt(3) / 2 * (d / 2) ** 2)
    elif number == 17:
        w = patch.get("size1", 2)
        t = patch.get("size4", 0.05)
        shape = wp.box(w, 2, 2).faces("+Z").shell(t)
        # Side strips and quarter cylinders, then the base slab, bottom edge
        # quarter cylinders, and four spherical octants at the bottom corners.
        expected = (
            2 * (2 * (w + 2) * t + pi * t * t)
            + 2 * w * t
            + pi / 2 * (w + 2) * t * t
            + 2 * pi * t**3 / 3
        )
    elif number == 19:
        t = patch.get("size3", 0.5)
        diameter = patch.get("size7", 0.25)
        shape = (
            wp.box(4, 2, t)
            .faces(">Z")
            .workplane()
            .rect(3.5, 1.5, forConstruction=True)
            .vertices()
            .cskHole(0.125, diameter, 82, depth=None)
        )
        r, R = 0.0625, diameter / 2
        depth = (R - r) / math.tan(math.radians(41))
        expected = 8 * t - 4 * pi * (r * r * (t - depth) + depth * (R * R + R * r + r * r) / 3)
    elif number == 22:
        r = patch.get("rectangle_width", 10)
        h = patch.get("rectangle_length", 10)
        shape = wp.rect(r, h, False).revolve()
        expected = pi * r * r * h
    else:
        raise ValueError("unknown example")
    solid = shape.val()
    if not solid.isValid() or len(solid.Solids()) != 1 or solid.Volume() <= 0:
        raise ValueError("invalid reference solid")
    if expected is not None and not math.isclose(solid.Volume(), expected, rel_tol=1e-7):
        raise ValueError(f"volume mismatch for example {number}")
    return solid


def cases(examples: Path, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in (ROOT / "results/sources/inventory.jsonl").read_text().splitlines()
    ]
    specs = []
    for number, patches in PATCHES.items():
        (entry,) = [
            e
            for e in rows
            if e["source"] == "cadquery" and e["path"].startswith(f"Ex{number:03d}_")
        ]
        src = examples / entry["path"]
        with src.open("rb") as f:
            data = f.read(entry["bytes"] + 1)
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"inventory mismatch for {src.name}")

        def save(patch, suffix):
            path = root / (src.stem + suffix + ".brep")
            reference(number, patch).exportBrep(str(path))
            return str(path.resolve())

        specs.append(
            dict(
                source=str(src.resolve()),
                revision=REVISION,
                reference=save({}, ""),
                edits=[
                    {"set": p, "reference": save(p, f"-edit-{i}")} for i, p in enumerate(patches)
                ],
            )
        )
    return specs
