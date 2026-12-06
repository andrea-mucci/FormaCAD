"""Recover curved ribbons with independently editable width, height and path stations."""

import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.Geom import Geom_BSplineSurface
from OCP.gp import gp_Pnt
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger as Ints, TColStd_Array1OfReal as Reals
from scipy.interpolate import PchipInterpolator
from formacad.kernel.section_loft import array
from scipy.ndimage import gaussian_filter1d

import formacad.eval.loft_scores as loft_scores_module
import formacad.data.sources as sources_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.sections as sections_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.ribbon31.v1"


def build(recipe):
    check(recipe.get("schema") == SCHEMA, "unknown ribbon")
    axis = recipe["axis"]
    check(type(axis) is int and 0 <= axis < 3, "invalid axis")
    stations = np.asarray(recipe["stations_mm"], float)
    check(
        stations.ndim == 2 and stations.shape[1] == 6 and 4 <= len(stations) <= 33,
        "expected 4 to 33 stations",
    )
    check(
        np.isfinite(stations).all()
        and abs(stations).max() <= 1e6
        and (np.diff(stations[:, 0]) > 1e-5).all(),
        "invalid stations",
    )
    scale = np.asarray(recipe["section_scale"], float)
    check(scale.shape == (2,) and ((scale >= 0.1) & (scale <= 5)).all(), "invalid scale")
    widths = stations[:, 3:5] * scale
    check((widths > 1e-5).all(), "empty section")
    # Interpolate the dimensions themselves. Positive Bezier width and height
    # poles and strictly increasing x prevent foldovers between stations.
    x = stations[:, 0].copy()
    controls = np.column_stack([stations[:, :3], widths, stations[:, 5] * scale[1]])
    slope = PchipInterpolator(x, controls)(x, 1)
    poles = [controls[0]]
    for i, dx in enumerate(np.diff(x)):
        poles.extend(
            [
                controls[i] + dx * slope[i] / 3,
                controls[i + 1] - dx * slope[i + 1] / 3,
                controls[i + 1],
            ]
        )
    poles = np.asarray(poles)
    check((poles[:, 3:5] > 0).all(), "collapsed ribbon")
    corners = np.array(
        [
            np.roll(
                np.column_stack(
                    [
                        poles[:, 0],
                        poles[:, 1] + (i * poles[:, 3] + j * poles[:, 5]) / 2,
                        poles[:, 2] + j * poles[:, 4] / 2,
                    ]
                ),
                axis,
                axis=1,
            )
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
    )
    faces = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        grid = TColgp_Array2OfPnt(1, 2, 1, len(poles))
        for k, side in enumerate((a, b), 1):
            for j, point in enumerate(side, 1):
                grid.SetValue(k, j, gp_Pnt(*point))
        surface = Geom_BSplineSurface(
            grid,
            array(Reals, [0.0, 1.0]),
            array(Reals, x.tolist()),
            array(Ints, [2, 2]),
            array(Ints, [4] + [3] * (len(x) - 2) + [4]),
            1,
            3,
            False,
            False,
        )
        faces.append(cq.Face(BRepBuilderAPI_MakeFace(surface, 1e-7).Face()))
    for end in (0, -1):
        wire = cq.Wire.makePolygon([cq.Vector(*v) for v in corners[:, end]], close=True)
        faces.append(cq.Face.makeFromWires(wire))
    solid = cq.Solid.makeSolid(cq.Shell.makeShell(faces))
    check(
        solid.isValid() and solid.Volume() > 0 and sections_module.genus(solid) == 0,
        "invalid ribbon",
    )
    return solid


def export(recipe, path):
    solid = build(recipe)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "part.step"
        solid.exportStep(str(stage))
        result = channel_repair_module.reopen(stage)
        check(
            sections_module.genus(result) == 0
            and np.isclose(result.Volume(), solid.Volume(), rtol=1e-4),
            "changed ribbon STEP",
        )
        os.link(stage, path)
    return result


def robust(a, y, u, span):
    w = np.exp(-0.5 * (u / max(abs(u).max(), 0.02)) ** 2)
    weight = w
    for _ in range(4):
        fit = np.linalg.lstsq(a * weight[:, None], y * weight, rcond=None)[0]
        err = abs(y - a @ fit)
        weight = w / np.maximum(1, err / max(np.median(err) * 2, span * 0.002))
    return fit


def estimate(p, n, axis):
    """Fit upper and lower envelopes, then the paired sides and local shear."""
    q = np.roll(p, -axis, axis=1)
    normals = np.roll(n, -axis, axis=1)
    x = q[:, 0]
    span = np.ptp(x)
    check(span > 0, "flat input")
    grid = np.linspace(x.min() + 0.008 * span, x.max() - 0.008 * span, 21)

    def neighbors(mask, pos):
        ids = np.flatnonzero(mask)
        check(len(ids) >= 32, "missing side")
        ids = ids[np.argsort(abs(x[ids] - pos))[: max(12, len(ids) // 12)]]
        u = (x[ids] - pos) / span
        check(abs(u).min() < 0.13, "unsupported interval")
        return ids, u

    bounds = []
    for sign in (-1, 1):
        mask = sign * normals[:, 2] > np.maximum(0.12, abs(normals[:, 1]))
        vals = []
        for pos in grid:
            ids, u = neighbors(mask, pos)
            vals.append(robust(np.c_[np.ones_like(u), u], q[ids, 2], u, span)[0])
        bounds.append(gaussian_filter1d(vals, 0.42, mode="nearest"))
    low, high = bounds
    check(np.all(high > low), "crossing sides")
    rows = []
    mask = abs(normals[:, 1]) > np.maximum(0.12, abs(normals[:, 2]))
    for pos, z, h in zip(grid, (low + high) / 2, high - low, strict=True):
        ids, u = neighbors(mask, pos)
        v = (q[ids, 2] - z) / h
        side = np.sign(normals[ids, 1]) / 2
        check(side.min() < 0 < side.max() and np.ptp(v) > 0.2, "missing paired walls")
        design = np.c_[np.ones_like(u), side, v, u, u * v, u * u]
        y, w, shear = robust(design, q[ids, 1], u, span)[:3]
        check(0 < w < 2 * span and abs(shear) < 2 * span, "unstable wall estimate")
        rows.append([pos, y, z, w, h, shear])
    # Reject clouds that cannot be explained by a single strip before invoking OCCT.
    y, z, w, h, shear = [np.interp(x, grid, col) for col in np.asarray(rows).T[1:]]
    v = (q[:, 2] - z) / h
    outside = (abs(q[:, 1] - y - v * shear) > 0.6 * w + 0.025 * span) | (abs(v) > 0.65)
    check(outside.mean() < 0.12, "outside ribbon envelope")
    return dict(schema=SCHEMA, axis=int(axis), section_scale=[1.0, 1.0], stations_mm=rows)


def recover(arrays, folder):
    p, n = (np.asarray(arrays[k], float) for k in ("points_mm", "normals"))
    span = np.ptp(p, axis=0)
    errors = []
    for axis in np.argsort(-span):
        try:
            r = estimate(p, n, axis)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp)
                shape = export(r, stage / "part.step")
                tri = loft_scores_module.triangles(shape)
                audit = channel_repair_module.support(p, n, span, tri)
                check(
                    audit["accepted"]
                    and min(audit[k] for k in ("observed", "supported", "aligned")) >= 0.90,
                    "weak ribbon support",
                )
                sources_module.write(stage / "recipe.json", r)
                for name in ("part.step", "recipe.json"):
                    os.link(stage / name, folder / name)
                return dict(candidate="ribbon", action="review", support=audit, tunnels=0), tri
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            errors.append(str(exc))
    return dict(candidate=None, action="request_more_observations", reasons=errors), None


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "loft19_eval": "loft_scores_module",
        "o": "sources_module",
        "repair29": "channel_repair_module",
        "sections23": "sections_module",
    },
)
