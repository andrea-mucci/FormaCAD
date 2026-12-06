"""Recover an editable planar extrusion from oriented observations alone."""

import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

import formacad.eval.loft_scores as loft_scores_module
import formacad.data.sources as sources_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.sections as sections_module
from formacad.kernel.loft_sections import corners, cross
from formacad.data.mesh_io import check

SCHEMA = "formacad.profile31.v1"


def frame(points, normals, weights):
    """Vote for a pair of opposed end planes, including tilted extrusions."""
    bins, ids = np.unique(np.rint(100 * normals), axis=0, return_inverse=True)
    votes = np.bincount(ids, weights=weights)
    for index in np.argsort(-votes)[:24]:
        axis = channel_repair_module.unit(bins[index])
        near = abs(normals @ axis) > 0.999
        direction = np.sign(normals[near] @ axis)
        axis = channel_repair_module.unit(
            (normals[near] * (weights[near] * direction)[:, None]).sum(0)
        )
        z = points @ axis
        cosine = normals @ axis
        low = (cosine < -0.999) & (z < z.min() + 0.01 * np.ptp(z))
        high = (cosine > 0.999) & (z > z.max() - 0.01 * np.ptp(z))
        side = abs(cosine) < 0.04
        if min(low.sum(), high.sum()) < 8 or side.sum() < 48 or (low | high | side).mean() < 0.99:
            continue
        a, b = np.median(z[low]), np.median(z[high])
        center = points.mean(0)
        origin = center + (a - center @ axis) * axis
        x = channel_repair_module.unit(np.cross(np.eye(3)[abs(axis).argmin()], axis))
        return origin, np.stack([x, np.cross(axis, x), axis]), float(b - a), side
    raise ValueError("no supported parallel caps and perpendicular walls")


def cycles(p, n):
    """Assign one successor and predecessor to each sample, favoring forward tangents."""
    check(4 <= len(p) <= 4096, "unsupported wall sample count")
    t = np.c_[-n[:, 1], n[:, 0]]
    d, j = cKDTree(p).query(p, min(64, len(p)))
    i = np.arange(len(p))[:, None]
    u = (p[j] - p[:, None]) / np.maximum(d[:, :, None], 1e-12)
    a = (u * t[:, None]).sum(2)
    b = (u * t[j]).sum(2)
    c = d * (1 + 2 * (2 - a - b) + 5 * np.maximum(-np.minimum(a, b), 0))
    # Sparse matching can stall on symmetric wall samples. Preserve the same
    # allowed edges and floating costs in a bounded dense assignment (128 MiB max).
    costs = np.full((len(p), len(p)), np.inf)
    costs[i, j] = np.where(c > 0, c, np.inf)
    starts, following = linear_sum_assignment(costs)
    seen = set()
    for start in starts:
        if start in seen:
            continue
        ring = []
        k = start
        while k not in seen:
            seen.add(k)
            ring.append(k)
            k = following[k]
        # Isolated two-way matches have no enclosed area.
        if len(ring) >= 4:
            yield p[ring], t[ring]


def outline(p, t, scale):
    """Complete sharp corners by intersecting tangents across short observation gaps."""
    q, v = np.roll(p, -1, axis=0), np.roll(t, -1, axis=0)
    den = cross(t, v)
    good = abs(den) > 0.35
    a = cross(q - p, v) / np.where(good, den, 1)
    b = cross(t, q - p) / np.where(good, den, 1)
    good &= (a > 1e-5) & (b > 1e-5) & (a + b < 2 * np.linalg.norm(q - p, axis=1))
    curve = np.insert(p, np.flatnonzero(good) + 1, p[good] + a[good, None] * t[good], axis=0)
    ring = corners(curve, 224, tolerance=scale * 0.00085, minimum=3)
    try:
        sections_module.disjoint([ring])
    except ValueError:
        # An extrapolated corner may cut across a nearby contour segment.
        # Fall back to measured samples. Build validates the complete set again.
        ring = corners(p, 224, tolerance=scale * 0.00085, minimum=3)
    return ring


def infer(points, normals, planar_probs=None):
    p, n = np.asarray(points, float), np.asarray(normals, float)
    check(
        p.ndim == 2 and p.shape == n.shape and p.shape[1] == 3 and 64 <= len(p) <= 65536,
        "invalid cloud",
    )
    check(
        np.isfinite(p).all()
        and np.isfinite(n).all()
        and np.all(np.linalg.norm(n, axis=1) > 1e-8)
        and np.all(np.ptp(p, axis=0) > 1e-6),
        "invalid observations",
    )
    weights = np.ones(len(p))
    if planar_probs is not None:
        prob = np.asarray(planar_probs, float)
        check(
            prob.shape == weights.shape and ((prob >= 0) & (prob <= 1)).all(),
            "invalid planar probabilities",
        )
        weights = 0.1 + prob
    n = channel_repair_module.unit(n)
    origin, axes, h, side = frame(p, n, weights)
    ids = np.flatnonzero(side)
    if len(ids) > 4096:
        ids = np.random.default_rng(31).choice(ids, 4096, replace=False)
    xy = (p[ids] - origin) @ axes[:2].T
    direction = channel_repair_module.unit(n[ids] @ axes[:2].T)
    scale = np.ptp(xy, axis=0).max()
    rings = []
    used = 0
    for line, tangent in cycles(xy, direction):
        if abs(sections_module.signed(line)) < scale**2 * 1e-6:
            continue
        rings.append(outline(line, tangent, scale))
        used += len(line)
    check(used >= 0.94 * len(ids) and 1 <= len(rings) <= 16, "fragmented profile")
    rings.sort(key=sections_module.signed, reverse=True)
    check(
        sections_module.signed(rings[0]) > 0
        and all(sections_module.signed(r) < 0 for r in rings[1:]),
        "expected a single exterior",
    )
    return dict(
        schema=SCHEMA,
        origin_mm=origin.tolist(),
        axes=axes.tolist(),
        height_mm=h,
        outer_mm=rings[0].tolist(),
        holes_mm=[r[::-1].tolist() for r in rings[1:]],
    )


def build(r):
    check(isinstance(r, dict) and r.get("schema") == SCHEMA, "invalid profile schema")
    origin = np.asarray(r.get("origin_mm"), float)
    axes = np.asarray(r.get("axes"), float)
    check(
        origin.shape == (3,)
        and np.all(abs(origin) < 1e6)
        and axes.shape == (3, 3)
        and np.allclose(axes @ axes.T, np.eye(3), atol=1e-8, rtol=0)
        and np.linalg.det(axes) > 0,
        "invalid frame",
    )
    h = r.get("height_mm")
    check(type(h) in (int, float) and 1e-6 < h < 1e6, "invalid height")
    holes = r.get("holes_mm")
    check(type(holes) is list and len(holes) < 16, "invalid openings")
    rings = []
    for raw in [r.get("outer_mm"), *holes]:
        check(type(raw) is list and 3 <= len(raw) <= 224, "invalid outline length")
        ring = np.asarray(raw, float)
        check(
            ring.shape == (len(raw), 2)
            and np.all(abs(ring) < 1e6)
            and sections_module.signed(ring) > 1e-10,
            "invalid outline",
        )
        rings.append(ring)
    check(sum(map(len, rings)) <= 1600, "profile complexity limit")
    sections_module.disjoint(rings)
    check(sections_module.parents(rings) == [None] + [0] * len(holes), "misplaced hole")
    wires = [cq.Wire.makePolygon((origin + ring @ axes[:2]).tolist(), close=True) for ring in rings]
    solid = cq.Solid.extrudeLinear(wires[0], wires[1:], tuple(h * axes[2]))
    area = sections_module.signed(rings[0]) - sum(sections_module.signed(x) for x in rings[1:])
    check(sections_module.checked(solid, h * area) == len(holes), "unexpected topology")
    return solid


def export(r, path):
    solid = build(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "part.step"
        solid.exportStep(str(stage))
        reopened = channel_repair_module.reopen(stage)
        check(
            sections_module.checked(reopened, solid.Volume()) == len(r["holes_mm"]), "changed STEP"
        )
        os.link(stage, path)
    return reopened


def recover(arrays, folder, planar_probs=None):
    report = dict(
        candidate=None, action="request_more_observations", weighted=planar_probs is not None
    )
    try:
        p, n = (np.asarray(arrays[k], float) for k in ("points_mm", "normals"))
        r = infer(p, n, planar_probs)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            tri = loft_scores_module.triangles(export(r, stage / "part.step"))
            audit = channel_repair_module.support(p, n, np.ptp(p, axis=0), tri)
            report["support"] = audit
            # On narrow walls a sparse nearest sample can lie on the opposite
            # face. Recheck orientation against a denser deterministic surface.
            surface, normals = channel_repair_module.sample(tri, 131072)
            span = np.ptp(p, axis=0)
            _, nearest = cKDTree(surface / span).query(p / span)
            aligned = (normals[nearest] * channel_repair_module.unit(n)).sum(1) > 0.5
            report["dense_aligned"] = float(aligned.mean())
            check(
                audit["accepted"]
                and min(report["dense_aligned"], audit["observed"], audit["supported"]) >= 0.90,
                "insufficient surface support",
            )
            sources_module.write(stage / "recipe.json", r)
            for name in ("part.step", "recipe.json"):
                os.link(stage / name, folder / name)
            report.update(candidate="profile", action="review", tunnels=len(r["holes_mm"]))
            return report, tri
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        report["reason"] = str(exc)
        return report, None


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
