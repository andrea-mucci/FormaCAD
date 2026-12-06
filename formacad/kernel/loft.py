"""Fit or rebuild an editable ruled section loft in a local coordinate frame."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import cadquery as cq
import numpy as np

from formacad.kernel.loft_sections import area, cross, fit, inside
from formacad.data.sources import blob, unique, write
from formacad.data.mesh_io import BINARY_LIMIT, check, read_mesh


def intersects(a, b, same=False):
    # Inclusive segment crossing, including touching edges and collinear overlap.
    p = a[:, None, :]
    q = np.roll(p, -1, axis=0)
    r = b[None, :, :]
    s = np.roll(r, -1, axis=1)
    overlap = (
        np.maximum(np.minimum(p, q), np.minimum(r, s))
        <= np.minimum(np.maximum(p, q), np.maximum(r, s)) + 1e-9
    ).all(2)
    hits = (
        overlap
        & (cross(q - p, r - p) * cross(q - p, s - p) <= 0)
        & (cross(s - r, p - r) * cross(s - r, q - r) <= 0)
    )
    if same:
        for k in (-1, 0, 1):
            hits[np.arange(len(a)), (np.arange(len(a)) + k) % len(a)] = False
    return hits.any()


CIRCLES = "formacad.circle-loft20.v1"


def circle_wire(row, z):
    x, y, r = map(float, row)
    return cq.Wire.makeCircle(r, (x, y, float(z)), (0, 0, 1))


def validate(r):
    check(
        isinstance(r, dict) and r.get("schema") in ("formacad.loft19.v1", CIRCLES), "invalid recipe"
    )
    circles = r["schema"] == CIRCLES
    h = r.get("height_mm")
    idx = r.get("floor_index")
    check(
        type(h) in (float, int) and 0.01 <= h <= 10000 and type(idx) is int and idx >= 0,
        "invalid height or floor",
    )
    levels = np.asarray(r.get("levels"), dtype=float)
    check(
        levels.ndim == 1
        and 2 <= len(levels) <= (66 if circles else 18)
        and idx <= len(levels) - 2
        and levels[0] == 0
        and levels[-1] == 1
        and np.all(np.diff(levels) * h > 1e-5),
        "invalid normalized section heights",
    )
    holes = r.get("openings")
    check(isinstance(holes, list) and len(holes) <= 2 and (not idx or holes), "invalid openings")
    families = []
    for j, raw in enumerate([r.get("outer"), *holes]):
        p = np.asarray(raw, dtype=float)
        if circles:
            check(
                p.shape == (len(levels) - (idx if j else 0), 3)
                and len(p) >= 2
                and np.isfinite(p).all()
                and np.abs(p).max() <= 10000
                and np.min(p[:, 2]) > 1e-5,
                "invalid circular sections",
            )
            families.append(p)
            continue
        check(
            p.ndim == 3
            and p.shape[0] == len(levels) - (idx if j else 0)
            and len(p) >= 2
            and 4 <= p.shape[1] <= 48
            and p.shape[2] == 2
            and np.isfinite(p).all()
            and np.abs(p).max() <= 10000,
            "invalid ring dimensions",
        )
        for q in p:
            check(
                area(q) > 1e-7
                and np.min(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)) > 1e-6
                and not intersects(q, q, True),
                "degenerate or crossing ring",
            )
        families.append(p)
    if circles:
        check(len(holes) <= 1, "only one circular opening supported")
        if holes:
            outer, inner = families[0][idx:], families[1]
            clearance = (
                outer[:, 2] - inner[:, 2] - np.linalg.norm(outer[:, :2] - inner[:, :2], axis=1)
            )
            check(np.min(clearance) > 1e-5, "opening crosses circular boundary")
        return families
    for i, outer in enumerate(families[0][idx:]):
        for j, hole in enumerate(families[1:]):
            q = hole[i]
            check(
                inside(outer, q[0]) and not intersects(outer, q), "opening crosses outer boundary"
            )
            for other in families[1 : j + 1]:
                b = other[i]
                check(
                    not intersects(b, q) and not inside(b, q[0]) and not inside(q, b[0]),
                    "openings overlap",
                )
    return families


def body(r):
    families = validate(r)
    levels = np.array(r["levels"]) * r["height_mm"]
    result = None
    for j, family in enumerate(families):
        z = levels[r["floor_index"] if j else 0 :]
        wires = [
            circle_wire(ring, h)
            if r["schema"] == CIRCLES
            else cq.Wire.makePolygon([(float(x), float(y), float(h)) for x, y in ring], close=True)
            for ring, h in zip(family, z)
        ]
        part = cq.Solid.makeLoft(wires, ruled=True)
        check(
            part.isValid() and len(part.Solids()) == 1 and part.Volume() > 0, "invalid section loft"
        )
        if result is None:
            result = part
        else:
            expected = result.Volume() - part.Volume()
            result = result.cut(part)
            check(
                result.isValid()
                and len(result.Solids()) == 1
                and expected > 0
                and math.isclose(result.Volume(), expected, rel_tol=2e-5),
                "opening cut failed or leaves the body",
            )
    return result


def reopen(path, volume):
    shape = cq.importers.importStep(str(path)).val()
    check(
        shape.isValid()
        and len(shape.Solids()) == 1
        and math.isclose(shape.Volume(), volume, rel_tol=2e-5),
        "reopened STEP mismatch",
    )
    return shape


def export(recipe, out, native=False):
    out = Path(out)
    check(not out.exists(), "choose a fresh output")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp).resolve()
        stage = root / "model"
        stage.mkdir(mode=0o700)
        shape = body(recipe)
        write(stage / "recipe.json", recipe)
        path = stage / "part.step"
        shape.exportStep(str(path))
        actual = reopen(path, shape.Volume())
        report = dict(
            volume_mm3=actual.Volume(),
            openings=len(recipe["openings"]),
            step_reopened=True,
            frame="local",
            original_history_recovered=False,
        )
        if native:
            script = Path(__file__).resolve()
            with (root / "native.log").open("w") as log:
                run = subprocess.run(
                    [
                        script.parents[2] / "scripts/freecad-python",
                        script.parents[2] / "cadbench/loft19_fc.py",
                        stage,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=240,
                )
            if run.returncode:
                raise ValueError(
                    "native recompute failed: "
                    + (root / "native.log").read_text(errors="replace")[-700:]
                )
            rows = []
            for name, factor in [("initial", 1), ("taller", 1.05)]:
                expected = shape.Volume() * factor
                other = reopen(stage / (name + ".step"), expected)
                check(
                    np.allclose(
                        other.BoundingBox().zlen, recipe["height_mm"] * factor, rtol=1e-5, atol=1e-4
                    ),
                    "native height mismatch",
                )
                rows.append(dict(name=name, height_factor=factor, volume_mm3=other.Volume()))
            report["native"] = rows
        write(stage / "checks.json", report)
        stage.rename(out)
    return report


def read(path):
    path = Path(path)
    return read_mesh(
        blob(path.parent, path.name, 32 * 1024**2), path.suffix.lower(), binary_limit=BINARY_LIMIT
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "build"):
        p = sub.add_parser(name)
        p.add_argument("source", type=Path)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--native", action="store_true")
        if name == "fit":
            p.add_argument("--axis", choices=list("xyz"), default="z")
            p.add_argument("--sections", type=int, default=9)
            p.add_argument("--sides", type=int, default=16)
    args = parser.parse_args()
    try:
        recipe = (
            fit(read(args.source), args.axis, args.sections, args.sides)
            if args.command == "fit"
            else json.loads(
                blob(args.source.parent, args.source.name, 1024**2), object_pairs_hook=unique
            )
        )
        print(json.dumps(export(recipe, args.output, args.native), indent=2))
    except (ValueError, TypeError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
