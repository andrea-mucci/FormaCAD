"""Review upright height from registered rays, with independent side silhouette checks."""

import numpy as np

from formacad.data import camera


def noise(obs):
    """Estimate per-ray sigma from end-view second differences (planar trends cancel).

    The Gaussian MAD factor includes sqrt(1+4+1) for the three independent
    samples. The median tolerates occasional crossings of steps or silhouettes.
    Never infer an arbitrary tolerance from severely degraded data.
    """
    differences = []
    for prefix in camera.VIEWS:
        mask, depth = obs[prefix + "mask"][2], obs[prefix + "depth_mm"][2]
        for axis in (0, 1):
            valid = np.lib.stride_tricks.sliding_window_view(mask, 3, axis=axis).all(-1)
            differences.append(np.diff(depth.astype(float), n=2, axis=axis)[valid])
    values = np.concatenate(differences)
    if len(values) < 60:
        raise ValueError("insufficient end rays to estimate noise")
    sigma = float(np.median(abs(values)) / (0.67449 * np.sqrt(6)))
    if not np.isfinite(sigma) or sigma > 0.65:
        raise ValueError("unresolved end noise")
    return sigma


def _end(obs, prefix, sign, pitch, sigma):
    mask = obs[prefix + "mask"][2]
    row, col = np.nonzero(mask)
    z = obs[prefix + "depth_mm"][2][mask].astype(float)
    # Start near the exterior return. Trim away floors after fitting the tilt.
    exterior = sign * z >= np.quantile(sign * z, 0.985) - max(1.2, 5.6 * sigma)
    xy = (np.column_stack((col, row)) - 31.5) * pitch
    return xy[exterior], z[exterior]


def side_points(obs):
    """Yield camera-relative measured XYZ for the four side views."""
    pitch = float(obs["pitch_mm"])
    for prefix in camera.VIEWS:
        for axis in (0, 1):
            mask = obs[prefix + "mask"][axis]
            row, col = ((idx - 31.5) * pitch for idx in np.nonzero(mask))
            depth = obs[prefix + "depth_mm"][axis][mask]
            yield np.roll(np.column_stack((depth, col, row)), axis, axis=1)


def _side_limits(obs, pitch, slopes):
    levels = []
    for xyz in side_points(obs):
        if np.max(abs(xyz[:, 2])) >= 31.5 * pitch:
            raise ValueError("clipped side silhouette")
        z = xyz[:, 2] - xyz[:, :2] @ slopes
        levels.append([z.max(), z.min()])
    return np.asarray(levels)


def _fit(obs):
    """Require two broad, parallel terminal patches consistent with all four side views."""
    camera.validate_observation(obs)
    if "negative_mask" not in obs:
        raise ValueError("opposing views required")
    pitch = float(obs["pitch_mm"])
    sigma = noise(obs)
    trim = max(0.4, 3.8 * sigma)
    ends = [_end(obs, prefix, sign, pitch, sigma) for prefix, sign in zip(camera.VIEWS, (1, -1))]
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
        if np.max(abs(residual[keep])) <= trim:
            break
        keep &= abs(residual) <= trim
    else:
        raise ValueError("unstable end fit")
    tilt = np.linalg.norm(fit[:2])
    if tilt > 0.04 or np.std(residual[keep]) > 0.035 + 1.25 * sigma:
        raise ValueError("unsupported tilt or nonplanar ends")
    if (
        np.max(abs(_side_limits(obs, pitch, fit[:2]) + [pitch / 2, -pitch / 2] - fit[2:]))
        > pitch * 1.1
    ):
        raise ValueError("side silhouettes disagree with terminal planes")
    height = float((fit[2] - fit[3]) / np.hypot(1, tilt))
    if not 1 <= height <= 500:
        raise ValueError("unsupported separation")
    return fit, dict(
        height_mm=height,
        estimated_noise_mm=sigma,
        plane_slopes=fit[:2].tolist(),
        midplane_intercept_mm=float(fit[2:].mean()),
        support_upper_lower=support,
        stage="after solver",
        method="opposing end planes with side silhouette checks",
        review_required=True,
        approved=False,
    )


def measure(obs):
    """Estimate plane separation without the additional review checks."""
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
    limits = _side_limits(obs, pitch, fit[:2])
    high, low = limits[:, 0].max(), limits[:, 1].min()
    excess = max(0.0, high - fit[2], fit[3] - low)
    if not np.isfinite(excess) or excess > 0.10 + 0.5 * result["estimated_noise_mm"]:
        raise ValueError("side rays extend beyond fitted ends")
    return dict(
        result,
        opposing_overlap_xyz=overlap.tolist(),
        side_excess_mm=float(excess),
        warning="Check calibration, registration, both ends and the interior independently. Shared errors can pass.",
    )
