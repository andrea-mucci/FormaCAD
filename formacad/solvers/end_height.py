"""Review upright height from registered rays, with independent side silhouette checks."""

import numpy as np

from formacad.data import camera


def _end(obs, prefix, sign, pitch):
    mask = obs[prefix + "mask"][2]
    row, col = np.nonzero(mask)
    z = obs[prefix + "depth_mm"][2][mask].astype(float)
    # Start near the exterior return. Trim away floors after fitting the tilt.
    exterior = sign * z >= np.quantile(sign * z, 0.985) - 1.2
    xy = (np.column_stack((col, row)) - 31.5) * pitch
    return xy[exterior], z[exterior]


def _side_limits(obs, pitch):
    levels = []
    for prefix in camera.VIEWS:
        mask = obs[prefix + "mask"]
        # Z runs along rows in X views and columns in Y views.
        for hits in (mask[0].any(1), mask[1].any(0)):
            indices = np.flatnonzero(hits)
            if indices[0] == 0 or indices[-1] == 63:
                raise ValueError("clipped side silhouette")
            levels.append((np.array([indices[-1] + 1, indices[0]]) - 32) * pitch)
    return np.asarray(levels)


def _fit(obs):
    """Require two broad, parallel terminal patches consistent with all four side views."""
    camera.validate_observation(obs)
    if "negative_mask" not in obs:
        raise ValueError("opposing views required")
    pitch = float(obs["pitch_mm"])
    ends = [_end(obs, prefix, sign, pitch) for prefix, sign in zip(camera.VIEWS, (1, -1))]
    xy = np.vstack([p for p, _ in ends])
    z = np.concatenate([v for _, v in ends])
    upper = np.arange(len(z)) < len(ends[0][1])
    design = np.column_stack((xy, upper, ~upper))
    keep = np.ones(len(z), bool)
    for _ in range(8):
        support = []
        for patch in (upper, ~upper):
            points = xy[patch & keep]
            if len(points) < 24 or np.linalg.eigvalsh(np.cov(points.T)).min() < 2 * pitch**2:
                raise ValueError("insufficient distributed end support")
            support.append(len(points))
        fit, _, rank, _ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
        if rank != 4:
            raise ValueError("singular plane fit")
        residual = z - design @ fit
        if np.max(abs(residual[keep])) <= 0.4:
            break
        keep &= abs(residual) <= 0.4
    else:
        raise ValueError("unstable end fit")
    tilt = np.linalg.norm(fit[:2])
    if tilt > 0.03 or np.std(residual[keep]) > 0.16:
        raise ValueError("unsupported tilt or nonplanar ends")
    if np.max(abs(_side_limits(obs, pitch) - fit[2:])) > pitch * 1.1:
        raise ValueError("side silhouettes disagree with terminal planes")
    height = float((fit[2] - fit[3]) / np.hypot(1, tilt))
    if not 1 <= height <= 500:
        raise ValueError("unsupported separation")
    return fit, dict(
        height_mm=height,
        support_upper_lower=support,
        stage="after solver",
        method="opposing end planes with side silhouette checks",
        review_required=True,
        approved=False,
    )


def measure(obs):
    """Historical plane estimate retained for paired comparisons and replay."""
    return _fit(obs)[1]


def review(obs):
    """Withhold inconsistent fits. Agreement cannot establish scale or hidden geometry."""
    fit, result = _fit(obs)
    front, rear = obs["mask"], obs["negative_mask"]
    common = (front & rear).sum((1, 2))
    overlap = common / np.maximum(front.sum((1, 2)), rear.sum((1, 2)))
    if min(overlap) < 0.8:
        raise ValueError("opposing views lack shared support")

    # Back-project each valid side ray. Its observed Z must lie between
    # the fitted ends at that ray's XY, even when the end masks agree.
    pitch = float(obs["pitch_mm"])
    low, high = np.inf, -np.inf
    for prefix in camera.VIEWS:
        for axis in (0, 1):
            mask = obs[prefix + "mask"][axis]
            row, col = (idx - 31.5 for idx in np.nonzero(mask))
            depth = obs[prefix + "depth_mm"][axis][mask]
            if axis == 0:
                x, y, z = depth, col * pitch, row * pitch
            else:
                x, y, z = row * pitch, depth, col * pitch
            level = z - fit[0] * x - fit[1] * y
            low, high = min(low, level.min()), max(high, level.max())
    excess = max(0.0, high - fit[2], fit[3] - low)
    if not np.isfinite(excess) or excess > 0.15:
        raise ValueError("side rays extend beyond fitted ends")
    return dict(
        result,
        opposing_overlap_xyz=overlap.tolist(),
        side_excess_mm=float(excess),
        warning="Check calibration, registration, both ends and the interior independently. Shared errors can pass.",
    )
