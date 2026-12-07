"""Measure upright stock from two supported parallel end faces in an oriented cloud."""

import numpy as np


def measure(obs):
    """Fit common slopes and two intercepts. Reject sparse or inconsistent ends."""
    points, normals = (np.asarray(obs[k], float) for k in ("points_mm", "normals"))
    if (
        points.ndim != 2
        or points.shape[1:] != (3,)
        or not 24 <= len(points) <= 65536
        or normals.shape != points.shape
        or not np.isfinite([points, normals]).all()
    ):
        raise ValueError("invalid oriented cloud")
    norm = np.linalg.norm(normals, axis=1)
    if np.any((norm < 0.8) | (norm > 1.2)):
        raise ValueError("expected unit surface normals")
    xyz = points - np.median(points, axis=0)
    z = xyz[:, 2]
    low, high = np.quantile(z, [0.005, 0.995])
    nz = normals[:, 2] / norm
    # A broad orientation cone tolerates noisy normals. Restrict support to
    # the exterior to keep inner floors and shoulders out of the initial fit.
    band = max(0.65, 0.012 * np.ptp(xyz[:, :2], axis=0).max())
    lower = (nz < -0.9) & (abs(z - low) <= band)
    upper = (nz > 0.9) & (abs(z - high) <= band)
    design = np.column_stack((xyz[:, :2], lower, upper))
    keep = lower | upper
    for _ in range(4):
        for end in (lower, upper):
            xy = xyz[end & keep, :2]
            if len(xy) < 12 or np.linalg.eigvalsh(np.cov(xy.T)).min() < 1:
                raise ValueError("insufficient distributed support on both ends")
        fit, _, rank, _ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
        if rank != 4 or np.linalg.norm(fit[:2]) > 0.04:
            raise ValueError("unsupported pose")
        residual = abs(z - design @ fit)
        if np.all(residual[keep] <= 0.4):
            break
        keep &= residual <= 0.4
    else:
        raise ValueError("inconsistent caps")
    height = float((fit[3] - fit[2]) / np.sqrt(1 + fit[:2] @ fit[:2]))
    if not 1 <= height <= 500 or abs(height - (high - low)) > 2 * band:
        raise ValueError("implausible cap separation")
    return dict(
        height_mm=height,
        support=[int((end & keep).sum()) for end in (lower, upper)],
        stage="after solver",
        review_required=True,
        approved=False,
    )


def reviewed_height(obs, draft):
    """Return a separate candidate. Keep the raw estimate and dependent geometry under review."""
    fitted = measure(obs)
    return dict(
        **fitted,
        raw_height_mm=draft["height_mm"],
        candidate=dict(draft, height_mm=fitted["height_mm"]),
        warning="Recheck topology, floor fractions and dependent dimensions before rebuilding.",
    )
