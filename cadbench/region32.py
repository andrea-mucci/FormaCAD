"""Infer connected stacks of editable polygonal regions from oriented samples."""

import copy
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from scipy.spatial import cKDTree

from . import (
    generate31,
    loft19_eval,
    observations23,
    organic16 as o,
    profile31,
    repair29,
    sections23,
)
from .organic16_mesh import check

SCHEMA = "formacad.region32.v1"


def local(recipe):
    """Use the existing checked planar stack format in a rigid local frame."""
    check(isinstance(recipe, dict) and recipe.get("schema") == SCHEMA, "invalid region schema")
    axes = np.asarray(recipe.get("axes"), float)
    origin = np.asarray(recipe.get("origin_mm"), float)
    check(
        axes.shape == (3, 3)
        and np.allclose(axes @ axes.T, np.eye(3), atol=1e-8, rtol=0)
        and np.linalg.det(axes) > 0
        and origin.shape == (3,)
        and np.all(abs(origin) < 1e6),
        "invalid frame",
    )
    stack = dict(
        schema=sections23.SCHEMA, levels_mm=recipe.get("levels_mm"), layers=recipe.get("layers")
    )
    sections23.validate(stack)
    check(len(stack["layers"]) >= 2, "expected multiple layers")
    return stack


def scaled(recipe, factor):
    stack = local(recipe)
    check(type(factor) in (float, int) and np.isfinite(factor) and factor > 0, "invalid scale")
    lo = stack["levels_mm"][0]
    result = copy.deepcopy(recipe)
    result["levels_mm"] = [lo + (v - lo) * factor for v in stack["levels_mm"]]
    local(result)
    return result


def build(recipe):
    shape = sections23.build(local(recipe))
    plane = cq.Plane(recipe["origin_mm"], recipe["axes"][0], recipe["axes"][2])
    return shape.moved(plane.location)


def export(recipe, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "part.step"
        try:
            shape = build(recipe)
            shape.exportStep(str(stage))
            restored = repair29.reopen(stage)
            check(
                sections23.checked(restored, shape.Volume()) == sections23.genus(shape),
                "changed STEP topology",
            )
        except OSError:
            raise
        except Exception as exc:
            raise ValueError(f"region reconstruction failed: {exc}") from exc
        stage.chmod(0o600)
        os.link(stage, path)
    return restored


def frames(n, planar_probs=None):
    """Try dominant normal directions, merging antipodal votes."""
    sign = np.sign(n[np.arange(len(n)), np.abs(n).argmax(1)])
    aligned = n * sign[:, None]
    _, ids, counts = np.unique(aligned.round(4), axis=0, return_inverse=True, return_counts=True)
    votes = counts
    if planar_probs is not None:
        prob = np.asarray(planar_probs, float)
        check(prob.shape == (len(n),) and ((prob >= 0) & (prob <= 1)).all(), "invalid plane scores")
        votes = np.bincount(ids, weights=0.1 + prob)
    for i in np.argsort(-votes)[:8]:
        if counts[i] < max(16, 0.025 * len(n)):
            continue
        z = repair29.unit(aligned[ids == i].mean(0))
        cosine = abs(n @ z)
        if np.any((cosine > 0.002) & (cosine < 0.999998)):
            continue
        x = repair29.unit(np.cross(np.eye(3)[abs(z).argmin()], z))
        yield np.stack([x, np.cross(z, x), z])


def layer(xy, n, scale):
    check(len(xy) >= 24, "insufficient wall evidence")
    if len(xy) > 4096:
        idx = np.random.default_rng(32).choice(len(xy), 4096, replace=False)
        xy, n = xy[idx], n[idx]
    rings = []
    used = 0
    for points, tangent in profile31.cycles(xy, repair29.unit(n)):
        if abs(sections23.signed(points)) <= scale**2 * 1e-6:
            continue
        ring = profile31.outline(points, tangent, scale)
        if len(ring) > 64:
            ring = sections23.corners(ring, 64, minimum=3)
        # Snap nearly coincident seams before boolean fusion of adjacent slabs.
        ring = np.rint(ring / (scale * 1e-5)) * (scale * 1e-5)
        rings.append(ring)
        used += len(points)
    check(used >= len(xy) * 0.95 and 1 <= len(rings) <= 16, "fragmented layer")
    sections23.disjoint(rings)
    owners = sections23.parents(rings)
    positive = [sections23.signed(r) > 0 for r in rings]
    for i, owner in enumerate(owners):
        check(
            positive[i] == (owner is None or not positive[owner]), "inconsistent loop orientation"
        )
    return [
        dict(
            outer=r.tolist(),
            holes=[h[::-1].tolist() for j, h in enumerate(rings) if owners[j] == i],
        )
        for i, r in enumerate(rings)
        if positive[i]
    ]


def infer(p, n, axes):
    origin = p.mean(0)
    xyz, normals = (p - origin) @ axes.T, n @ axes.T
    z = xyz[:, 2]
    span = np.ptp(z)
    caps = abs(normals[:, 2]) > 0.999998
    heights = np.sort(z[caps])
    groups = np.split(heights, np.flatnonzero(np.diff(heights) > span * 1e-4) + 1)
    check(3 <= len(groups) <= 9 and min(map(len, groups)) >= 4, "missing stepped cap evidence")
    levels = np.array([np.median(g) for g in groups])
    check(
        min(np.diff(levels)) > span * 0.005
        and max(np.ptp(g) for g in groups) < span * 0.0002
        and levels[0] - z.min() < span * 0.0002
        and z.max() - levels[-1] < span * 0.0002,
        "uncertain level boundaries",
    )
    layers = []
    for a, b in zip(levels[:-1], levels[1:], strict=True):
        side = ~caps & (z >= a) & (z < b)
        layers.append(layer(xyz[side, :2], normals[side, :2], np.ptp(xyz, axis=0).max()))
    return dict(
        schema=SCHEMA,
        origin_mm=origin.tolist(),
        axes=axes.tolist(),
        levels_mm=levels.tolist(),
        layers=layers,
    )


def audit(arrays, tri, p, n, span):
    views = generate31.views(arrays, tri)
    check(
        views["accepted"]
        and all(v["iou"] >= 0.92 and v["mean_depth_error"] < 0.045 for v in views["views"]),
        "inconsistent registered views",
    )
    support = repair29.support(p, n, span, tri)
    check(min(support["observed"], support["supported"]) >= 0.94, "insufficient surface support")
    surface, normals = repair29.sample(tri, 131072)
    distance, nearest = cKDTree(surface / span).query(p / span)
    aligned = (normals[nearest] * n).sum(1) > 0.5
    check(aligned.mean() >= 0.94 and distance.max() < 0.055, "unexplained wall or floor")
    return dict(projection=views, support=support, dense_aligned=float(aligned.mean()))


def recover(arrays, folder, planar_probs=None):
    folder = Path(folder)
    for name in ("part.step", "recipe.json"):
        if os.path.lexists(folder / name):
            raise FileExistsError(folder / name)
    _, _, _, _, span = observations23.frame(arrays)
    p = np.asarray(arrays["points_mm"], float)
    n = repair29.unit(np.asarray(arrays["normals"], float))
    errors = []
    for axes in frames(n, planar_probs):
        try:
            recipe = infer(p, n, axes)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp)
                shape = export(recipe, stage / "part.step")
                tri = loft19_eval.triangles(shape)
                detail = audit(arrays, tri, p, n, span)
                o.write(stage / "recipe.json", recipe)
                for name in ("part.step", "recipe.json"):
                    os.link(stage / name, folder / name)
                detail.update(
                    candidate="region",
                    action="review",
                    tunnels=sections23.genus(shape),
                    layers=len(recipe["layers"]),
                )
                return detail, tri
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            errors.append(str(exc))
    return dict(
        candidate=None,
        action="request_more_observations",
        reasons=errors or ["no stepped extrusion axis"],
    ), None
