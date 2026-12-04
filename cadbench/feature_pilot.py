"""Generate trusted local reference fixtures for patterns, curves and finishes."""

import argparse
import math
from pathlib import Path
import shutil
import subprocess

from .fixtures import write_rows, write_json
from .phase1 import ROOT, run
from .roundtrip import verify


def reference(name, patch):
    import cadquery as cq

    if name == "ring":
        inner = patch.get("inner", 14)
        sweep = patch.get("sweep", 360)
        # Draw in the opposite direction to the input. Use a separate radial section.
        return (
            cq.Workplane("XZ")
            .moveTo(inner, 10)
            .lineTo(22, 10)
            .lineTo(22, 8)
            .threePointArc((24, 5), (22, 2))
            .lineTo(22, 0)
            .lineTo(inner, 0)
            .close()
            .revolve(sweep, (0, 0), (0, 1))
            .val()
        )
    radius = patch.get("pitch_radius", 26)
    pts = [
        (radius * math.cos(i * math.pi / 3), radius * math.sin(i * math.pi / 3)) for i in range(6)
    ]
    return (
        cq.Workplane("XY")
        .box(80, 80, 8)
        .faces(">Z")
        .workplane()
        .pushPoints(pts)
        .hole(6)
        .edges(">Z")
        .chamfer(patch.get("bevel", 0.8))
        .edges("<Z")
        .fillet(patch.get("rounding", 1.2))
        .val()
    )


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    with (root / "generation.log").open("wb") as log:
        subprocess.run(
            [ROOT / "scripts/freecad-python", ROOT / "scripts/native-feature-fixtures.py", root],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=90,
        )
    specs = []
    for name, patches in (
        ("ring", [{"sweep": 210}, {"inner": 16}]),
        ("pattern", [{"pitch_radius": 29}, {"bevel": 1.1, "rounding": 1.6}]),
    ):
        shutil.copyfile(ROOT / "examples/curves" / f"{name}.py", root / f"{name}.py")
        targets = []
        for i, patch in enumerate([{}, *patches]):
            path = root / f"{name}-{i}.step"
            reference(name, patch).exportStep(str(path))
            targets.append(path.name)
        specs.append(
            dict(
                source=name + ".py",
                reference=targets[0],
                edits=[dict(set=p, reference=t) for p, t in zip(patches, targets[1:])],
            )
        )
    for name, patch in [
        ("LinearPattern", {"LinearPattern_Length": 21}),
        ("PolarPattern", {"Sketch001_C0": 2.5}),
        ("Fillet", {"Fillet_Radius": 1.5}),
        ("Chamfer", {"Chamfer_Size": 1.5}),
    ]:
        specs.append(
            dict(
                source=name + ".FCStd",
                reference=name + "-original.step",
                edits=[dict(set=patch, reference=name + "-edited.step")],
            )
        )
    write_rows(root / "manifest.jsonl", specs)
    return specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    a = p.parse_args()
    root = a.output.resolve()
    specs = prepare(root)
    report = run(specs, root, root / "converted", a.jobs, 240)
    result = verify(root)
    write_json(root / "roundtrip.json", result)
    print({k: v for k, v in result.items() if k != "records"})
    return int(report["grades"] != {"A": len(specs)} or result["files_passed"] != 2 * len(specs))


if __name__ == "__main__":
    raise SystemExit(main())
