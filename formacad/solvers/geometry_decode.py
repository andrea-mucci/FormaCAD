"""Constrain predicted section contours with observed oriented surface samples."""

import numpy as np
import formacad.models.edit_generator as edit_generator_module
from formacad.kernel.loft_sections import inside
from formacad.data.mesh_io import check

ANGLES = np.arange(24) * np.pi / 12
RAYS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def basis(theta):
    a = theta[:, None] * np.arange(1, 8)
    return np.column_stack((np.ones(len(theta)), np.cos(a), np.sin(a)))


def interpolate(outline, levels):
    radial = np.column_stack(
        [np.interp(levels, edit_generator_module.LEVELS, v) for v in outline.T]
    )
    return np.stack(
        [np.interp(ANGLES, edit_generator_module.ANGLES, v, period=2 * np.pi) for v in radial]
    )


def fit_outer(points, levels, prior):
    """Local linear axial regression with regularized periodic angular modes."""
    if len(points) < 80:
        return prior
    z = points[:, 2]
    radius = np.linalg.norm(points[:, :2], axis=1)
    angles = np.arctan2(points[:, 1], points[:, 0])
    design = basis(angles)
    sample = basis(ANGLES)
    penalty = np.r_[0.002, np.tile(0.005 + 0.0002 * np.arange(1, 8) ** 3, 2)]
    result = []
    for level, anchor in zip(levels, prior, strict=True):
        distance = z - level
        width = max(
            0.032, np.partition(abs(distance), min(68, len(z) - 1))[min(68, len(z) - 1)] * 0.65
        )
        use = abs(distance) < 3 * width
        dz = distance[use] / width
        x = design[use]
        x = np.column_stack((x, x * dz[:, None]))
        y = radius[use]
        w = np.exp(-0.5 * dz**2)
        reference = np.r_[np.linalg.lstsq(sample, anchor, rcond=None)[0], np.zeros(sample.shape[1])]
        ridge = np.r_[penalty, penalty * 2]
        weights = w.copy()
        for _ in range(4):
            xt = x.T * weights
            coeff = np.linalg.solve(xt @ x + np.diag(ridge), xt @ y + ridge * reference)
            residual = y - x @ coeff
            weights = w / (1 + (residual / max(0.006, 2 * np.median(abs(residual)))) ** 2)
        fitted = sample @ coeff[: sample.shape[1]]
        # Correct mean chord sag for the 24-sided reconstruction.
        result.append(np.clip(fitted * 1.0057, 0.075, 1.75))
    return np.asarray(result)


def shell_ratio(points, levels, outer, predicted):
    if len(points) < 30:
        return float(np.clip(predicted, 0.15, 0.995))
    theta = np.arctan2(points[:, 1], points[:, 0]) % (2 * np.pi)
    z = points[:, 2]
    radii = np.linalg.norm(points[:, :2], axis=1)
    a = theta * len(ANGLES) / (2 * np.pi)
    i = a.astype(int) % len(ANGLES)
    j = np.searchsorted(levels, z).clip(1, len(levels) - 1)
    t = (z - levels[j - 1]) / (levels[j] - levels[j - 1])

    def at(k):
        k = k % len(ANGLES)
        return (1 - t) * outer[j - 1, k] + t * outer[j, k]

    ref = ((1 - (a - i)) * at(i) + (a - i) * at(i + 1)) / 1.0057
    ratio = float(np.median(radii / ref))
    return float(np.clip(ratio, 0.15, 0.995))


def circles(inner, normals, predicted):
    """Two center estimates from votes along inward normals, followed by line fits."""
    if len(inner) < 20:
        return np.array([[-0.38, 0.0], [0.38, 0.0]]), np.repeat(predicted, 2)
    vote = inner + normals * np.clip(predicted, 0.17, 0.33)
    direction = np.linalg.eigh(np.cov(vote.T))[1][:, -1]
    offset = vote @ direction
    groups = offset > np.median(offset)
    for _ in range(4):
        centers = []
        radii = []
        for side in [False, True]:
            selected = groups == side
            if selected.sum() < 5:
                return np.array([[-0.38, 0.0], [0.38, 0.0]]), np.repeat(predicted, 2)
            center = np.median(vote[selected], axis=0)
            p = inner[selected]
            v = normals[selected]
            perp = np.column_stack((-v[:, 1], v[:, 0]))
            for _ in range(3):
                distance = np.linalg.norm(p - center, axis=1)
                error = abs(np.sum(perp * (p - center), axis=1)) + abs(
                    distance - np.median(distance)
                )
                weight = 1 / (1 + (error / 0.12) ** 2)
                center = np.linalg.solve(
                    (perp.T * weight) @ perp + 0.1 * np.eye(2),
                    (perp.T * weight) @ np.sum(perp * p, axis=1) + 0.1 * center,
                )
            centers.append(center)
            radii.append(np.median(np.linalg.norm(p - center, axis=1)))
        groups = np.linalg.norm(vote - centers[1], axis=1) < np.linalg.norm(
            vote - centers[0], axis=1
        )
    return np.asarray(centers), np.asarray(radii)


def clearance(ring, center):
    edges = np.roll(ring, -1, axis=0) - ring
    t = (np.sum((center - ring) * edges, axis=1) / np.sum(edges**2, axis=1)).clip(0, 1)
    return np.linalg.norm(ring + t[:, None] * edges - center, axis=1).min()


def pair(outer, inner, normals, predicted):
    c, r = circles(inner, normals, predicted)
    if np.linalg.norm(c[0] - c[1]) < 0.12:
        c = np.array([[-0.38, 0.0], [0.38, 0.0]])
    span = np.median(np.linalg.norm(outer, axis=2), axis=1)
    span /= np.mean(span)
    holes = []
    for center, radius in zip(c, r, strict=True):
        centers = span[:, None] * center
        check(
            all(inside(a, b) for a, b in zip(outer, centers, strict=True)),
            "predicted opening outside exterior",
        )
        clear = np.array([clearance(a, b) for a, b in zip(outer, centers, strict=True)])
        sizes = np.minimum(
            np.minimum(span * max(0.04, radius), 0.94 * clear),
            0.46 * span * np.linalg.norm(c[0] - c[1]),
        )
        check(sizes.min() > 0.01, "insufficient clearance for two openings")
        holes.append(centers[:, None] + sizes[:, None, None] * RAYS[None, ::2])
    return holes


def decode(clouds, frame, normals, kind, outline, ratio, floor, refine=True):
    points = clouds.get("points")
    oriented = refine and points is not None and normals is not None
    exterior = interior = normal_xy = np.empty((0, 3))
    if oriented:
        normals = np.asarray(normals, dtype=float)
        check(
            normals.shape == points.shape
            and np.isfinite(normals).all()
            and np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=0.02),
            "expected aligned outward unit normals",
        )
        side = np.linalg.norm(normals[:, :2], axis=1) > 0.12
        dot = np.sum(normals[:, :2] * points[:, :2], axis=1)
        exterior = points[side & (dot > 0)]
        mask = side & (dot < 0)
        interior = points[mask]
        normal_xy = normals[mask, :2]
        normal_xy /= np.linalg.norm(normal_xy, axis=1, keepdims=True)
    idx = int(kind.endswith("cavity"))
    floor = float(np.clip(floor, 0.006, 0.6))
    if idx and refine:
        evidence = []
        for cloud in clouds.values():
            z, n = np.unique(np.round(cloud[:, 2], 5), return_counts=True)
            sel = (z > 0.001) & (z < 0.65) & (n >= 5)
            if sel.any():
                k = np.argmax(n * sel)
                evidence.append((n[k] / len(cloud), z[k]))
        if evidence:
            floor = float(max(evidence)[1])
    dense = oriented and kind in ("cavity", "through") and ratio > 0.86
    count = 15 if dense else 10
    levels = np.linspace(0, 1, count)
    if idx:
        levels = np.r_[0.0, np.linspace(floor, 1.0, count)]
    radial = fit_outer(exterior, levels, interpolate(outline, levels))
    outer = radial[:, :, None] * RAYS
    holes = []
    if kind.startswith("double"):
        holes = pair(outer[idx:], interior[:, :2], normal_xy, ratio)
    elif kind != "solid":
        ratio = shell_ratio(interior, levels, radial, ratio)
        if dense and len(exterior) >= 80:
            # Retain the fitted low angular modes and compensate the smaller chord sag.
            theta = np.arange(40) * np.pi / 20
            smooth = radial @ np.linalg.pinv(basis(ANGLES)).T @ basis(theta).T
            outer = (
                np.clip(smooth, 0.075, 1.75)[:, :, None]
                * (1.0021 / 1.0057)
                * np.column_stack((np.cos(theta), np.sin(theta)))
            )
        holes = [outer[idx:] * ratio]
    scale = frame["scale"]
    recipe = dict(
        schema="formacad.loft19.v1",
        height_mm=frame["height"],
        levels=levels.tolist(),
        floor_index=idx,
        outer=(outer * scale).tolist(),
        openings=[(h * scale).tolist() for h in holes],
        source=dict(local_order=[0, 1, 2], origin_in_permuted_mm=frame["origin"]),
    )
    return recipe, dict(
        oriented_refinement=oriented,
        exterior_samples=len(exterior),
        interior_samples=len(interior),
        floor_mm=levels[idx] * frame["height"],
        opening_scale=float(ratio) if len(holes) == 1 else None,
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"old": "edit_generator_module"})
