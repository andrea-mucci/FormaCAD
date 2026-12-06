"""Independent high-level references for the pinned interpolated plate and transition."""

import hashlib
import json
from .phase1 import ROOT
from .upstream_pilot import REVISION

PATCHES = {
    10: [{"height": 0.8}, {"knot2_y": 1.95}, {"knot4_x": 1.4, "knot4_y": 1.15}],
    18: [{"rise1": 3.5}, {"section0_radius": 1.3}, {"base_z": 0.4, "section1_x": 1.0}],
}


def reference(number, patch):
    import cadquery as cq

    if number == 10:
        points = [
            (2.75, 1.5),
            (2.5, patch.get("knot2_y", 1.75)),
            (2, 1.5),
            (patch.get("knot4_x", 1.5), patch.get("knot4_y", 1)),
            (1, 1.25),
            (0.5, 1),
            (0, 1),
        ]
        return (
            cq.Workplane("XY")
            .lineTo(3, 0)
            .lineTo(3, 1)
            .spline(points, includeCurrent=True)
            .close()
            .extrude(patch.get("height", 0.5))
            .val()
        )
    if number == 18:
        return (
            cq.Workplane("front")
            .box(4, 4, patch.get("base_z", 0.25))
            .faces(">Z")
            .circle(patch.get("section0_radius", 1.5))
            .workplane(offset=patch.get("rise1", 3))
            .rect(patch.get("section1_x", 0.75), 0.5)
            .loft(combine=True)
            .val()
        )
    raise ValueError("unknown section example")


def cases(examples, root):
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
        if hashlib.sha256(src.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("unrecognized section example")

        def save(patch, suffix):
            path = root / (src.stem + suffix + ".brep")
            reference(number, patch).exportBrep(str(path))
            return str(path.resolve())

        specs.append(
            dict(
                source=str(src.resolve()),
                revision=REVISION,
                reference=save({}, ""),
                edits=[dict(set=p, reference=save(p, f"-edit-{i}")) for i, p in enumerate(patches)],
            )
        )
    return specs
