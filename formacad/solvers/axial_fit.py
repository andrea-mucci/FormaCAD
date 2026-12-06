"""Observable controls and geometric fitting for one centered circular cut.

No target pose, generator seed, precise normal test or zero elevation is used.
Only the controls use training examples. A fit can overturn either draft class.
"""

from copy import deepcopy

import numpy as np


def _points(obs):
    points = np.asarray(obs["points_mm"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 8 or not np.isfinite(points).all():
        raise ValueError("expected finite XYZ samples")
    return points


def envelope(obs):
    """Translation-equivariant center and robust XYZ spans, in sensor units."""
    lo, hi = np.percentile(_points(obs), [0.5, 99.5], axis=0)
    if np.min(hi - lo) <= 0:
        raise ValueError("degenerate envelope")
    return (lo + hi) / 2, hi - lo


def _program(solid, through, center, spans, diameter, depth):
    width, length, height = map(float, spans)
    if solid == "cylinder":
        width = length = (width + length) / 2
    if min(width, length, height) < 0.004:
        raise ValueError("insufficient material")
    return dict(
        solid=solid,
        through=bool(through),
        center=np.asarray(center, dtype=float).tolist(),
        width=width,
        length=length,
        height=height,
        diameter=float(np.clip(diameter, 0.0011, min(width, length) - 0.0021)),
        depth=height if through else float(np.clip(depth, 0.0011, height - 0.0011)),
    )


def constant(programs):
    """Neutral fallback from training program labels, independent of observations."""
    if not programs:
        raise ValueError("empty training split")
    solid = (
        "cylinder" if sum(p["solid"] == "cylinder" for p in programs) > len(programs) / 2 else "box"
    )
    through = sum(p["through"] for p in programs) > len(programs) / 2
    spans = [np.median([p[k] for p in programs]) for k in ("width", "length", "height")]
    center = np.median([p["center"] for p in programs], axis=0)
    diameter = np.median([p["diameter"] for p in programs])
    blind = [p["depth"] for p in programs if not p["through"]]
    return _program(
        solid, through, center, spans, diameter, np.median(blind) if blind else spans[2] / 2
    )


class Controls:
    """Constant, box and retrieval controls, fitted once on the training split."""

    def __init__(self, training):
        if not training:
            raise ValueError("empty training split")
        self._recipes = [deepcopy(program) for program, _ in training]
        self._spans = np.stack([envelope(obs)[1] for _, obs in training])
        scale = self._spans.std(axis=0)
        self._scale = np.where(scale > 1e-8, scale, 1)
        programs = self._recipes
        self._constant = constant(programs)

    def median(self, obs):
        return deepcopy(self._constant)

    def box(self, obs):
        center, spans = envelope(obs)
        prior = self._constant
        return _program(
            prior["solid"], prior["through"], center, spans, prior["diameter"], prior["depth"]
        )

    def nearest(self, obs):
        center, spans = envelope(obs)
        distance = np.linalg.norm((self._spans - spans) / self._scale, axis=1)
        result = deepcopy(self._recipes[int(distance.argmin())])
        result["center"] = center.tolist()
        return result


def _top(obs):
    mask = np.asarray(obs["mask"], bool)[2]
    depth = np.asarray(obs["depth_mm"], float)[2]
    pitch = float(obs["pitch_mm"])
    center = np.asarray(obs["center_mm"], float)
    if (
        mask.ndim != 2
        or depth.shape != mask.shape
        or not mask.any()
        or not np.isfinite(depth[mask]).all()
        or center.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(pitch)
        or pitch <= 0
    ):
        raise ValueError("invalid top camera")
    row, col = np.indices(mask.shape)
    xyz = np.stack(
        (
            (col - (mask.shape[1] - 1) / 2) * pitch,
            (row - (mask.shape[0] - 1) / 2) * pitch,
            np.where(mask, depth, 0),
        ),
        axis=-1,
    )
    return xyz.reshape(-1, 3) + center, mask.ravel(), pitch


def _unit(v):
    length = np.linalg.norm(v)
    if length < 1e-10:
        raise ValueError("undefined direction")
    return v / length


def _normal(samples, fallback):
    """Trim outliers and fit a plane in sensor coordinates."""
    if len(samples) < 5:
        return fallback
    for _ in range(2):
        centered = samples - np.median(samples, axis=0)
        _, s, basis = np.linalg.svd(centered, full_matrices=False)
        if s[1] < 1e-6:
            return fallback
        axis = basis[-1]
        errors = abs(centered @ axis)
        samples = samples[errors <= max(0.01, 3 * np.median(errors))]
    return axis if axis @ fallback > 0 else -axis


def _frame(points, normals, spans, prior):
    z = points[:, 2]
    # Only exterior cap bands vote on the axial direction. Broad normal gates
    # tolerate perturbations, and both opposite caps supply independent planes.
    up = np.array([0.0, 0.0, 1.0])
    high = (normals[:, 2] > 0.8) & (z > spans[2] * 0.40)
    low = (normals[:, 2] < -0.8) & (z < -spans[2] * 0.40)
    axis = _unit(_normal(points[high], up) + _normal(points[low], up))
    y = _unit(np.cross(axis, [1.0, 0.0, 0.0]))
    x = np.cross(y, axis)
    frame = np.column_stack((x, y, axis))
    local = points @ frame
    direction = normals @ frame
    wall = (abs(direction[:, 2]) < 0.5) & ((local[:, :2] * direction[:, :2]).sum(1) > 0)
    # A box concentrates exterior normals along the two camera axes.
    diagonal = np.minimum(abs(direction[wall, 0]), abs(direction[wall, 1]))
    solid = (
        prior["solid"]
        if len(diagonal) < 8
        else ("box" if np.mean(diagonal > 0.15) < 0.35 else "cylinder")
    )
    if solid == "box":
        planes = []
        for side in (1, -1):
            for index in (0, 1):
                selected = wall & (side * direction[:, index] > 0.8)
                if selected.sum() < 5:
                    continue
                fitted = _normal(points[selected], frame[:, index])
                planes.append(fitted if index == 0 else np.cross(fitted, axis))
        if planes:
            y = _unit(np.cross(axis, np.mean(planes, axis=0)))
            frame = np.column_stack((np.cross(y, axis), y, axis))
    return solid, frame, high, low, wall


def _circle(xy):
    # Algebraic circle fit on exterior wall samples. Reject isolated bad returns.
    for _ in range(2):
        design = np.column_stack((2 * xy, np.ones(len(xy))))
        coeff, _, rank, _ = np.linalg.lstsq(design, (xy * xy).sum(1), rcond=None)
        if rank != 3:
            raise ValueError("insufficient cylindrical wall evidence")
        center = coeff[:2]
        radii = np.linalg.norm(xy - center, axis=1)
        radius = np.median(radii)
        residual = abs(radii - radius)
        xy = xy[residual <= max(0.02, 4 * np.median(residual))]
    return center, radius


def _ray_radius(radial, mask, below, limit, prior):
    """Select a radial change point. Missing outer rays may simply be dropout."""
    keep = radial < limit
    r = radial[keep]
    # A recessed hit supports a cut. A full-height hit argues against one.
    # Missing rays give weaker positive evidence because the sensor drops rays.
    vote = np.where(mask[keep], np.where(below[keep], 1.0, -1.0), 0.45)
    order = np.argsort(r)
    r = r[order]
    if len(r) < 2:
        return prior
    changes = np.flatnonzero(np.diff(r) > 1e-8)
    if not len(changes):
        return prior
    candidates = (r[changes] + r[changes + 1]) / 2
    scores = np.cumsum(vote[order])[changes]
    if scores.max() <= 0:
        return prior
    ties = candidates[np.isclose(scores, scores.max())]
    return ties[np.argmin(abs(ties - prior))]


def refine(obs, draft):
    """Fit cap planes, stock walls and bore. Use the draft only for weak evidence."""
    center, spans = envelope(obs)
    points = _points(obs) - center
    normals = np.asarray(obs["normals"], float)
    if normals.shape != points.shape or not np.isfinite(normals).all():
        raise ValueError("invalid oriented samples")
    solid, frame, high, low, wall = _frame(points, normals, spans, draft)
    local = points @ frame
    direction = normals @ frame
    lo, hi = np.percentile(local, [0.5, 99.5], axis=0)
    if high.any():
        hi[2] = np.median(local[high, 2])
    if low.any():
        lo[2] = np.median(local[low, 2])
    if solid == "cylinder" and wall.sum() >= 6:
        middle, radius = _circle(local[wall, :2])
        lo[:2], hi[:2] = middle - radius, middle + radius
    elif solid == "box":
        for index in (0, 1):
            for side, bound in ((1, hi), (-1, lo)):
                selected = wall & (side * direction[:, index] > 0.8)
                if selected.any():
                    bound[index] = np.median(local[selected, index])
    middle = (lo + hi) / 2
    spans = hi - lo
    center = center + frame @ middle
    local -= middle
    inner = (abs(direction[:, 2]) < 0.5) & ((local[:, :2] * direction[:, :2]).sum(1) < 0)
    rays, mask, pitch = _top(obs)
    # Project the ray grid to the estimated top plane even when a ray misses.
    at_cap = rays - center
    at_cap[:, 2] = (spans[2] / 2 - at_cap[:, :2] @ frame[:2, 2]) / frame[2, 2]
    radial = np.linalg.norm(at_cap @ frame[:, :2], axis=1)
    cut_depth = spans[2] / 2 - (rays - center) @ frame[:, 2]
    below = cut_depth > max(0.45, 0.25 * pitch)
    if inner.sum() >= 2:
        radius = np.median(np.linalg.norm(local[inner, :2], axis=1))
    else:
        radius = _ray_radius(radial, mask, below, min(spans[:2]) / 2, draft["diameter"] / 2)
    core = radial < max(0.68 * radius, pitch * 0.75)
    floor_depths = cut_depth[core & mask & below]
    if len(floor_depths) and len(floor_depths) >= 0.35 * core.sum():
        through = False
        depth = np.median(floor_depths)
    elif core.any() and not (mask & core).any():
        through = True
        depth = spans[2]
    else:
        through = draft["through"]
        depth = draft["depth"]
    return _program(solid, through, center, spans, 2 * radius, depth)


def confidence(obs, program):
    """Uncalibrated negative surface discrepancy, with a central visibility penalty."""
    xyz = _points(obs) - np.asarray(program["center"])
    half = np.array([program["width"], program["length"], program["height"]]) / 2
    radius = program["diameter"] / 2
    radial = np.linalg.norm(xyz[:, :2], axis=1)
    z = xyz[:, 2]
    floor = half[2] - program["depth"]
    # Signed planar distance to the stock boundary, negative inside.
    if program["solid"] == "box":
        delta = abs(xyz[:, :2]) - half[:2]
        exterior = np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(1), 0)
    else:
        exterior = radial - half[0]
    side = np.hypot(exterior, np.maximum(abs(z) - half[2], 0))
    top = np.hypot(z - half[2], np.maximum.reduce((exterior, radius - radial, np.zeros(len(z)))))
    inner = np.hypot(radial - radius, np.maximum.reduce((floor - z, z - half[2], np.zeros(len(z)))))
    bottom_gap = np.maximum(exterior, 0)
    if program["through"]:
        bottom_gap = np.maximum(bottom_gap, radius - radial)
    else:
        inner = np.minimum(inner, np.hypot(z - floor, np.maximum(radial - radius, 0)))
    bottom = np.hypot(z + half[2], bottom_gap)
    residual = np.minimum.reduce((side, top, inner, bottom)).mean()
    rays, mask, pitch = _top(obs)
    core = np.linalg.norm(rays[:, :2] - program["center"][:2], axis=1) < 0.6 * radius
    unexpected = np.mean(mask[core] == program["through"]) if core.any() else 1.0
    return -float(residual + pitch * unexpected)
