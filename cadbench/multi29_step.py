"""Rebuild a fluted recipe as a smooth solid and check the reopened STEP."""

import cadquery as cq
import numpy as np

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.Geom import Geom_BSplineSurface
from OCP.gp import gp_Pnt
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger as Integers, TColStd_Array1OfReal as Reals
from scipy.interpolate import CubicSpline
from . import sections23, loft26
from .organic16_mesh import check


def wall(levels, rings):
    # Interpolate uniform periodic samples. At each knot the cubic basis
    # weights on three adjacent perimeter poles are 1/6, 4/6 and 1/6.
    n = len(rings[0])
    eye = np.eye(n)
    weights = (4 * eye + np.roll(eye, 1, 0) + np.roll(eye, -1, 0)) / 6
    xy = np.linalg.solve(weights, np.asarray(rings))
    xyz = np.concatenate((xy, np.broadcast_to(levels[:, None, None], (*xy.shape[:2], 1))), axis=-1)
    slope = CubicSpline(levels, xyz)(levels, 1)
    poles = [xyz[0]]
    for i, h in enumerate(np.diff(levels)):
        poles.extend((xyz[i] + slope[i] * h / 3, xyz[i + 1] - slope[i + 1] * h / 3, xyz[i + 1]))
    grid = TColgp_Array2OfPnt(1, n, 1, len(poles))
    for j, layer in enumerate(poles, 1):
        for i, point in enumerate(layer, 1):
            grid.SetValue(i, j, gp_Pnt(*point))
    surface = Geom_BSplineSurface(
        grid,
        loft26.array(Reals, list(range(n + 1))),
        loft26.array(Reals, levels.tolist()),
        loft26.array(Integers, [1] * (n + 1)),
        loft26.array(Integers, [4] + [3] * (len(levels) - 2) + [4]),
        3,
        3,
        True,
        False,
    )
    face = cq.Face(BRepBuilderAPI_MakeFace(surface, 1e-7).Face())
    ends = [
        cq.Wire.assembleEdges(
            [e for e in face.Edges() if all(abs(v.Z - z) < 1e-6 for v in e.Vertices())]
        )
        for z in levels[[0, -1]]
    ]
    return face, *ends


def build(r):
    n = r["channels"]
    aspect = r["aspect"]
    radius = r["radius_mm"]
    height = r["height_mm"]

    def transform(x, y, h):
        a = h * r["twist"]
        s, c = np.sin(a), np.cos(a)
        wave = np.sin(np.pi * h)
        scale = radius * (1 + r["waist"] * wave)
        return (
            (x * c - y * s) * scale + r["bend"] * radius * wave,
            (x * s + y * c) * scale * aspect,
            h * height,
        )

    t = np.arange(48) * 2 * np.pi / 48
    radial = 1 + r["flute"] * np.cos(r["lobes"] * t)

    def loft(x, y, start):
        levels = np.linspace(start, 1, 9)
        return wall(levels * height, [np.column_stack(transform(x, y, h)[:2]) for h in levels])

    outside, bottom, top = loft(radial * np.cos(t), radial * np.sin(t), 0)
    faces = [outside]
    lower, upper = [], []
    t = np.arange(20) * 2 * np.pi / 20
    for j in range(n):
        angle = j * 2 * np.pi / n
        offset = 0 if n == 1 else 0.4
        x = offset * np.cos(angle) + r["bore_fraction"] * np.cos(t)
        y = offset * np.sin(angle) + r["bore_fraction"] * np.sin(t)
        through = j < r["through"]
        side, lo, hi = loft(x, y, 0 if through else r["floor_fraction"])
        faces.append(side)
        upper.append(hi)
        if through:
            lower.append(lo)
        else:
            faces.append(cq.Face.makeFromWires(lo))
    faces.extend((cq.Face.makeFromWires(bottom, lower), cq.Face.makeFromWires(top, upper)))
    return cq.Solid.makeSolid(cq.Shell.makeShell(faces))


def export(recipe, meta, path):
    check(not path.exists(), "choose a fresh STEP path")
    shape = build(recipe)
    check(shape.isValid() and sections23.genus(shape) == recipe["through"], "invalid smooth solid")
    shape.exportStep(str(path))
    try:
        reopened = cq.importers.importStep(str(path)).val()
        genus = sections23.genus(reopened)
        check(reopened.isValid() and genus == recipe["through"], "invalid STEP topology")
        volume = float(reopened.Volume())
        error = abs(volume / meta["volume_mm3"] - 1)
        check(error < 0.05, "STEP volume differs by over five percent")
        return dict(through=genus, volume_mm3=volume, relative_volume_error=error)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def benchmark(weights, output, count):
    """Exercise the complete editor on a fixed subset of the shifted suite."""
    import json
    from . import multi29 as m, organic28

    check(count > 0, "empty STEP suite")
    model = m.load(weights)
    output.mkdir(parents=True)
    rows = []
    for i in range(count):
        recipe = dict(organic28.design(3000000 + i), lobes=9 + i % 2)
        meta, obs = organic28.sample(recipe)
        action = int(recipe["through"] == recipe["channels"])
        target = m.target(action, recipe["channels"], recipe["through"])
        try:
            folder = output / f"example-{i:03}"
            report = m.edit(
                model, dict(recipe=recipe, mesh=meta), obs, m.SHIFT[action], folder, True
            )
            if report["status"] == "ask":
                rows.append({"status": "ask"})
            else:
                rows.append(
                    dict(
                        status="correct" if report["step"]["through"] == target else "wrong",
                        relative_volume_error=report["step"]["relative_volume_error"],
                    )
                )
            (folder / "input.json").write_text(
                json.dumps(dict(recipe=recipe, instruction=m.SHIFT[action]), indent=2) + "\n"
            )
        except (ValueError, RuntimeError) as exc:
            rows.append({"status": "failed"})
            (output / f"error-{i:03}.txt").write_text(str(exc))
        print(i, rows[-1], flush=True)
    (output / "summary.json").write_text(
        json.dumps(dict(size=model.size, examples=rows), indent=2) + "\n"
    )


if __name__ == "__main__":
    import argparse
    import os
    from pathlib import Path
    import torch

    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    benchmark(args.weights, args.output, args.count)
