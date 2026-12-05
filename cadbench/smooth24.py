"""Fit smooth editable profiles along a measured principal coordinate direction."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np

from . import loft19, loft19_eval as scan, loft19_sections as sec, organic16, sections23 as stack
from .organic16_mesh import BINARY_LIMIT, check, inspect

SCHEMA = "formacad.smooth24.v1"
ORDER = {"x": [1, 2, 0], "y": [2, 0, 1], "z": [0, 1, 2]}


def direction(normals, weights):
    # Favour axes where faces are caps or walls. Break ties using broad caps.
    n = np.abs(normals)
    penalty = weights @ np.minimum(n, 1 - n)
    cap = weights @ (n > 1 - 1e-8)
    return "xyz"[int(np.argmin(penalty - 0.2 * cap))]


def extract(tri, axis=None):
    tri = np.ascontiguousarray(tri, dtype=float)
    meta, n, w = inspect(tri, limit=BINARY_LIMIT)
    axis = direction(n, w) if axis is None else axis
    check(axis in ORDER, "invalid axis")
    local = np.ascontiguousarray(tri[:, :, ORDER[axis]])
    z = local[:, :, 2]
    flat = z[z.min(1) == z.max(1), 0]
    count = len(np.unique(np.r_[flat, z.min(), z.max()])) - 1
    component = np.abs(n[:, "xyz".index(axis)])
    prismatic = w @ np.minimum(component, 1 - component) < 0.001
    base = dict(schema=SCHEMA, axis=axis, source_genus=1 - (meta["vertices"] - len(tri) // 2) // 2)
    if not prismatic:
        try:
            # A single outer ring and optional opening can be lofted continuously.
            r = sec.fit(local, sections=7, sides=24)
            check(
                len(r["openings"]) <= 1 and r["source"]["sampling"] == "shared rays",
                "irregular loft",
            )
            return dict(base, mode="loft", profile=r)
        except ValueError:
            pass
    count = min(count, 8) if prismatic else 6
    return dict(base, mode="stack", profile=stack.extract(local, count))


def wire(r, z, periodic=False):
    """Split long straight chords and sharp corners away from smooth runs."""
    p = np.asarray(r, dtype=float)
    vectors = [cq.Vector(float(x), float(y), float(z)) for x, y in p]
    d = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(d, axis=1)
    u = d / lengths[:, None]
    turn = (u * np.roll(u, 1, axis=0)).sum(1)
    straight = lengths > 2.2 * np.median(lengths)
    breaks = np.flatnonzero((turn < np.cos(np.deg2rad(32))) | straight | np.roll(straight, 1))
    if periodic or not len(breaks):
        edges = [cq.Edge.makeSpline(vectors, periodic=True)]
    else:
        edges = []
        for a, b in zip(breaks, np.r_[breaks[1:], breaks[0] + len(p)], strict=True):
            points = [vectors[i % len(p)] for i in range(a, b + 1)]
            if len(points) < 4 or len(breaks) == 1:
                edges.extend(cq.Edge.makeLine(v, w) for v, w in zip(points, points[1:]))
            else:
                edges.append(cq.Edge.makeSpline(points))
    result = cq.Wire.assembleEdges(edges)
    check(result.isValid() and result.IsClosed(), "invalid fitted contour")
    return result


def layered(r):
    stack.validate(r)
    check(len(r["layers"]) <= 8, "too many layers")
    pieces = []
    expected = 0.0
    for i, regions in enumerate(r["layers"]):
        z = r["levels_mm"][i]
        h = r["levels_mm"][i + 1] - z
        for region in regions:
            loops = [wire(ring, z) for ring in [region["outer"], *region["holes"]]]
            face = cq.Face.makeFromWires(loops[0], loops[1:])
            check(face.isValid() and face.Area() > 0, "invalid smooth face")
            piece = cq.Solid.extrudeLinear(loops[0], loops[1:], (0, 0, h))
            check(piece.isValid() and piece.Volume(1e-6) > 0, "invalid extrusion")
            expected += piece.Volume(1e-6)
            pieces.append(piece)
    check(len(pieces) <= 32, "too many extrusions")
    shape = pieces[0] if len(pieces) == 1 else pieces[0].fuse(*pieces[1:]).clean()
    check(np.isclose(shape.Volume(1e-6), expected, rtol=1e-5), "inconsistent fused volume")
    return shape


def loft(r):
    loft19.validate(r)
    check(len(r["openings"]) <= 1 and len(r["levels"]) <= 8, "loft complexity limit")
    check(r.get("source", {}).get("local_order") == [0, 1, 2], "invalid loft frame")
    origin = np.asarray(r["source"]["origin_in_permuted_mm"], dtype=float)
    check(origin.shape == (3,) and np.all(np.abs(origin) <= 1e6), "invalid origin")
    z = np.array(r["levels"]) * r["height_mm"]

    def solid(loops, levels):
        wires = [wire(p, h, True) for p, h in zip(loops, levels, strict=True)]
        s = cq.Solid.makeLoft(wires, ruled=False)
        check(s.isValid() and s.Volume(1e-6) > 0, "invalid smooth loft")
        return s

    shape = solid(r["outer"], z)
    if r["openings"]:
        hole = solid(r["openings"][0], z[r["floor_index"] :])
        difference = shape.cut(hole)
        check(
            np.isclose(difference.Volume(1e-6), shape.Volume(1e-6) - hole.Volume(1e-6), rtol=0.002),
            "opening intersects outer wall",
        )
        shape = difference
    return shape.translate(tuple(origin))


def build(recipe):
    check(
        type(recipe) is dict
        and recipe.get("schema") == SCHEMA
        and recipe.get("axis") in ORDER
        and recipe.get("mode") in ("stack", "loft")
        and type(recipe.get("profile")) is dict,
        "invalid recipe",
    )
    shape = (layered if recipe["mode"] == "stack" else loft)(recipe["profile"])
    angle = {"x": 120, "y": -120, "z": 0}[recipe["axis"]]
    if angle:
        shape = shape.rotate((0, 0, 0), (1, 1, 1), angle)
    check(shape.isValid() and shape.Volume(1e-6) > 0, "invalid smooth solid")
    stack.genus(shape)
    return shape


def export(recipe, folder):
    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    check(not folder.exists(), "choose a fresh output")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        try:
            shape = build(recipe)
            path = stage / "part.step"
            shape.exportStep(str(path))
            imported = cq.importers.importStep(str(path))
            check(len(imported.vals()) == 1, "multiple STEP roots")
            actual = imported.val()
            genus = stack.genus(actual)
            check(
                actual.isValid()
                and genus == stack.genus(shape)
                and actual.Volume(1e-6) > 0
                and np.isclose(actual.Volume(1e-6), shape.Volume(1e-6), rtol=2e-4),
                "STEP round trip changed solid",
            )
            mesh = scan.triangles(actual)
        except OSError:
            raise
        except Exception as exc:
            raise ValueError(f"smooth reconstruction failed: {exc}") from exc
        organic16.write(stage / "recipe.json", recipe)
        organic16.write(
            stage / "checks.json",
            dict(
                cad_genus=genus,
                source_genus=recipe.get("source_genus"),
                volume_mm3=actual.Volume(1e-6),
                review_required=True,
            ),
        )
        stage.rename(folder)
    return mesh, genus


def recover(tri, folder):
    return export(extract(tri), folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--axis", choices=ORDER)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    if a.source.suffix.lower() == ".json":
        check(a.axis is None, "axis is stored in the recipe")
        recipe = json.loads(
            organic16.blob(a.source.parent, a.source.name, 1024**2),
            object_pairs_hook=organic16.unique,
        )
    else:
        recipe = extract(loft19.read(a.source), a.axis)
    export(recipe, a.output)
    print((a.output / "checks.json").read_text())
