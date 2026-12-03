"""Check four pinned CadQuery examples against manually transcribed OCCT references.

Use the v2.8.0 examples directory described in README.md. Source files are
copied after hash verification and parsed statically. This script never imports
them. The reference table encodes dimensions directly from human inspection.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .fixtures import write_json, write_rows
from .phase1 import ROOT, run

REVISION = "fb4c6d41863aee270c46ab64397f0d2675e74be0"
# Width parameter, nominal width, depth, thickness, bore radius, fixed bore centres.
CASES = {
    "Ex001_Simple_Block.py": ("length", 80, 60, 10, 0, []),
    "Ex002_Block_With_Bored_Center_Hole.py": ("length", 80, 60, 10, 11, [(0, 0)]),
    "Ex012_Creating_Workplanes_on_Faces.py": ("size1", 2, 3, 0.5, 0.25, [(0, 0)]),
    "Ex016_Using_Construction_Geometry.py": (
        "size1",
        2,
        2,
        0.5,
        0.0625,
        [(x, y) for x in (-0.75, 0.75) for y in (-0.75, 0.75)],
    ),
}


def reference(path, width, depth, height, radius, centres):
    import cadquery as cq
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from .geometry import _cut

    corner = gp_Pnt(-width / 2, -depth / 2, -height / 2)
    body = BRepPrimAPI_MakeBox(corner, width, depth, height).Shape()
    for x, y in centres:
        axis = gp_Ax2(gp_Pnt(x, y, -height), gp_Dir(0, 0, 1))
        tool = BRepPrimAPI_MakeCylinder(axis, radius, 2 * height).Shape()
        body = _cut(body, tool)
    shape = cq.Shape.cast(body)
    expected = height * (width * depth - len(centres) * math.pi * radius**2)
    if not shape.isValid() or not math.isclose(shape.Volume(), expected, rel_tol=1e-10):
        raise ValueError(f"invalid manual reference {path.name}")
    shape.exportBrep(str(path))
    return path.name


def prepare(examples, root):
    inventory = (ROOT / "results/sources/inventory.jsonl").read_bytes()
    entries = [json.loads(line) for line in inventory.splitlines()]
    specs = []
    for name, (key, width, *dimensions) in CASES.items():
        (entry,) = [r for r in entries if r["source"] == "cadquery" and r["path"] == name]
        with (examples / name).open("rb") as stream:
            content = stream.read(entry["bytes"] + 1)
        if len(content) != entry["bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError(f"Phase 0 inventory mismatch for {name}")
        (root / name).write_bytes(content)
        stem = Path(name).stem
        edits = []
        for i, factor in enumerate((1.25, 1.5)):
            new = width * factor
            ref = reference(root / f"{stem}-edit-{i}.brep", new, *dimensions)
            edits.append({"set": {key: new}, "reference": ref})
        specs.append(
            dict(
                source=name,
                revision=REVISION,
                edits=edits,
                reference=reference(root / f"{stem}.brep", width, *dimensions),
            )
        )
    write_rows(root / "manifest.jsonl", specs)
    return specs, hashlib.sha256(inventory).hexdigest()


def evidence(root, specs, inventory_hash, report):
    records = []
    for i, spec in enumerate(specs):
        directory = root / "converted" / f"{i:05d}"
        row = json.loads((directory / "record.json").read_text())
        checks = row.get("checks", [])
        equal = [c for c in checks if not c["expect_change"]]
        records.append(
            dict(
                source=spec["source"],
                sha256=row.get("sha256"),
                grade=row["grade"],
                outcome=row["outcome"],
                training_approved=False,
                nominal_width_mm=CASES[spec["source"]][1],
                edits=[e["set"] for e in spec["edits"]],
                references=row.get("references", []),
                checks=len(checks),
                passed=sum(c["passed"] for c in checks),
                max_equal_relative_difference=max(
                    (
                        c["relative_difference"]
                        for c in equal
                        if c["relative_difference"] is not None
                    ),
                    default=None,
                ),
                max_equal_bound_error_mm=max(
                    (c["max_bound_error_mm"] for c in equal), default=None
                ),
                **({"failure_stage": row["stage"]} if row["grade"] != "A" else {}),
            )
        )
    return dict(
        source=f"https://github.com/CadQuery/cadquery/tree/{REVISION}/examples",
        inventory_sha256=inventory_hash,
        total=len(records),
        grades=report["grades"],
        checks=sum(r["checks"] for r in records),
        passed=sum(r["passed"] for r in records),
        scope="Four selected translatable examples. Hand-authored OCCT references encode the "
        "nominal dimensions and two width edits per file. References and reconstruction share "
        "the geometry kernel. Source scripts were never executed. For Ex012 and Ex016 size1 "
        "replaces a literal. Grades cover only the tested edits against these references. "
        "No upstream runtime equivalence or general conversion yield is established.",
        training_approved=False,
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cadquery", type=Path, required=True, help="pinned examples directory")
    parser.add_argument("--output", type=Path, required=True, help="fresh run directory")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    specs, digest = prepare(args.cadquery, root)
    report = run(specs, root, root / "converted", args.jobs)
    result = evidence(root, specs, digest, report)
    write_json(root / "upstream.json", result)
    return int(result["grades"].get("A") != len(specs) or result["passed"] != result["checks"])


if __name__ == "__main__":
    raise SystemExit(main())
