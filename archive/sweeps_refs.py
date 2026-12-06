"""Measure individual solids from two pinned multi-output demonstrations separately."""

import argparse
import ast
from .split_sweeps import split
import json
from pathlib import Path

from .fixtures import write_json, write_rows
from .phase1 import ROOT, fingerprint, run
from .roundtrip import verify
from .sweeps import extract


def cases(examples, root):
    """Only the single-output helix belongs in the paired file survey."""
    import cadquery as cq
    from .upstream_pilot import REVISION

    inventory = (ROOT / "results/sources/inventory.jsonl").read_text().splitlines()
    (entry,) = [
        e
        for e in map(json.loads, inventory)
        if e["source"] == "cadquery" and e["path"].startswith("Ex025_")
    ]
    src = examples / entry["path"]
    if fingerprint(src) != entry["sha256"]:
        raise ValueError("unrecognized helix example")
    root.mkdir(parents=True, exist_ok=True)

    def save(index, patch):
        r, p, h = patch.get("r", 0.5), patch.get("p", 0.4), patch.get("h", 2.4)
        wire = cq.Wire.makeHelix(pitch=p, height=h, radius=r)
        shape = (
            cq.Workplane("XZ")
            .center(r, 0)
            .polyline(((-0.15, 0.1), (0, 0.05), (0, 0.35), (-0.15, 0.3)))
            .close()
            .sweep(cq.Workplane(obj=wire), isFrenet=True)
        )
        target = root / f"helix-{index}.brep"
        shape.val().exportBrep(str(target))
        return str(target.resolve())

    patches = [{"r": 0.65}, {"p": 0.48}, {"h": 2.0}]
    return [
        dict(
            source=str(src.resolve()),
            revision=REVISION,
            reference=save(0, {}),
            edits=[dict(set=patch, reference=save(i, patch)) for i, patch in enumerate(patches, 1)],
        )
    ]


def reference(number, name, scale):
    """Reviewed constructions independent of parsing, with uniformly resized sections."""
    import cadquery as cq

    if number == 23:
        points = [(0, 1), (1, 2), (2, 4)]
        path = cq.Workplane("XZ")
        section = cq.Workplane("XY")
        if name == "arcSweep":
            return section.circle(0.5 * scale).sweep(path.threePointArc((1, 1.5), (0, 1))).val()
        if name == "plineSweep":
            return section.circle(scale).sweep(path.polyline(points, includeCurrent=True)).val()
        section = section.rect(scale, scale) if name == "defaultRect" else section.circle(scale)
        return section.sweep(path.spline(points), isFrenet=name == "frenetShell").val()
    wp = cq.Workplane("YZ")
    path = cq.Workplane("XZ").moveTo(-10, 0).lineTo(10, 0)
    if name == "arcSweep":
        path = (
            cq.Workplane("XZ")
            .moveTo(-5, 4)
            .lineTo(0, 4)
            .threePointArc((4, 0), (0, -4))
            .lineTo(-5, -4)
        )
        wp = (
            wp.workplane(offset=-5)
            .moveTo(0, 4)
            .circle(1.5 * scale)
            .workplane(offset=5, centerOption="CenterOfMass")
            .circle(1.5 * scale)
            .moveTo(0, -8)
            .circle(scale)
            .workplane(offset=-5, centerOption="CenterOfMass")
            .circle(scale)
        )
    elif name == "defaultSweep":
        wp = (
            wp.workplane(offset=-10)
            .circle(2 * scale)
            .workplane(offset=10)
            .circle(scale)
            .workplane(offset=10)
            .circle(2 * scale)
        )
    elif name == "recttocircleSweep":
        wp = (
            wp.workplane(offset=-10)
            .rect(2 * scale, 2 * scale)
            .workplane(offset=8)
            .circle(scale)
            .workplane(offset=4)
            .circle(scale)
            .workplane(offset=8)
            .rect(2 * scale, 2 * scale)
        )
    elif name == "circletorectSweep":
        wp = (
            wp.workplane(offset=-10)
            .circle(scale)
            .workplane(offset=7)
            .rect(2 * scale, 2 * scale)
            .workplane(offset=6)
            .rect(2 * scale, 2 * scale)
            .workplane(offset=7)
            .circle(scale)
        )
    elif name == "specialSweep":
        wp = wp.circle(scale).workplane(offset=10).rect(2 * scale, 2 * scale)
    else:
        raise ValueError("unreviewed section")
    return wp.sweep(path, multisection=True).val()


def split_pinned(examples):
    import hashlib

    inventory = [
        json.loads(line)
        for line in (ROOT / "results/sources/inventory.jsonl").read_text().splitlines()
    ]
    for number in (23, 24):
        (row,) = [
            r
            for r in inventory
            if r["source"] == "cadquery" and r["path"].startswith(f"Ex{number:03d}_")
        ]
        raw = (examples / row["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("unreviewed sweep source")
        for name, shift, program in split(raw):
            yield number, name, row["sha256"], shift, program


def prepare(examples, root):
    root.mkdir(parents=True, exist_ok=False)
    specs = []
    rows = []
    for number, name, digest, shift, program in split_pinned(examples):
        key = f"Ex{number:03d}_{name}"
        source = root / (key + ".py")
        source.write_text(program + "\n")
        row = dict(
            output=key,
            display_translation_mm=shift,
            original_sha256=digest,
            derived_sha256=fingerprint(source),
        )
        rows.append(row)
        try:
            extract(ast.parse(program))
        except ValueError as exc:
            row.update(status="unsupported", error=str(exc))
            continue

        def save(label, scale):
            target = root / f"{key}-{label}.brep"
            reference(number, name, scale).exportBrep(str(target))
            return target.name

        row["index"] = len(specs)
        specs.append(
            dict(
                source=source.name,
                reference=save("nominal", 1),
                edits=[
                    dict(set=dict(section_scale=s), reference=save(str(i), s))
                    for i, s in enumerate((0.95, 1.05))
                ],
            )
        )
    write_rows(root / "manifest.jsonl", specs)
    write_json(root / "outputs.json", rows)
    return specs, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cadquery", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    args = p.parse_args()
    root = args.output.resolve()
    specs, rows = prepare(args.cadquery, root)
    run(specs, root, root / "converted", args.jobs, timeout=240)
    replay = verify(root, args.jobs)
    write_json(root / "roundtrip.json", replay)
    for row in rows:
        if "index" not in row:
            continue
        i = row["index"]
        record = json.loads((root / f"converted/{i:05d}/record.json").read_text())
        ok = record["grade"] == "A" and all(r["ok"] for r in replay["records"][2 * i : 2 * i + 2])
        row.update(
            status="verified" if ok else "failed",
            checks=sum(c["passed"] for c in record.get("checks", [])),
        )
        if not ok:
            row["error"] = record.get("error", "export replay failed")
    count = sum(r["status"] == "verified" for r in rows)
    write_json(
        root / "outputs.json",
        dict(
            scope="Separate named solids from hash-verified multi-output examples. Display translations recorded separately. Section size scale added for two edits. No original script executed. Excluded from whole-file coverage.",
            verified=count,
            total=len(rows),
            records=rows,
        ),
    )
    print(f"{count}/{len(rows)} individual outputs verified")
    return int(not rows or count != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
