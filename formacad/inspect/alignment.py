"""Screen opposing views of upright single-bore stock before fitting dimensions."""

import numpy as np
from scipy import ndimage

from formacad.data import opposing


def _cap(depth, mask, xy):
    """Estimate the two cap slopes and their noise covariance from a common annulus."""
    design = np.column_stack((xy[mask], np.ones(mask.sum())))
    if len(design) < 16 or np.linalg.matrix_rank(design) < 3:
        raise ValueError("insufficient shared cap support")
    slopes = np.linalg.lstsq(design, depth[mask], rcond=None)[0]
    residual = depth[mask] - design @ slopes
    variance = float(residual @ residual / (len(design) - 3))
    if not 0 < variance < 0.25:
        raise ValueError("unreliable cap fit")
    return slopes[:2], variance * np.linalg.inv(design.T @ design)[:2, :2]


def _largest(mask):
    labels, count = ndimage.label(mask)
    return int(np.bincount(labels.ravel())[1:].max()) if count else 0


def diagnostics(obs):
    """Use depth and support only. No simulator transform or fitted program enters."""
    opposing.validate_observation(obs)
    if "negative_mask" not in obs:
        raise ValueError("opposing views required")
    front, rear = map(np.asarray, (obs["mask"], obs["negative_mask"]))
    # Dropout usually leaves isolated misses. A displaced edge creates coherent
    # patches with support in just one direction. Keep directions and views separate.
    patch = max(
        _largest(a & ~b) for pair in zip(front, rear, strict=True) for a, b in (pair, pair[::-1])
    )
    spans, center = opposing.measure(obs)
    pitch = float(obs["pitch_mm"])
    pixels = (np.indices((64, 64))[::-1].transpose(1, 2, 0) - 31.5) * pitch
    xy = pixels - (center - obs["center_mm"])[:2]
    radius = np.linalg.norm(xy, axis=2) / min(spans[:2])
    ring = (radius > 0.37) & (radius < 0.46) & front[2] & rear[2]
    upper, cov_upper = _cap(np.asarray(obs["depth_mm"])[2], ring, xy)
    lower, cov_lower = _cap(np.asarray(obs["negative_depth_mm"])[2], ring, xy)
    delta = upper - lower
    tilt = float(np.sqrt(delta @ np.linalg.solve(cov_upper + cov_lower, delta)))
    if not np.isfinite(tilt):
        raise ValueError("invalid plane discrepancy")
    return dict(patch_pixels=patch, tilt_discrepancy=tilt, score=max(tilt, float(patch)))


# Rank 93 of 96 independent aligned captures, frozen before confirmation.
LIMIT = 5.0


def screen(obs):
    """Malformed views fail closed. A declared three-view rig has no opposing check."""
    try:
        opposing.validate_observation(obs)
        if "negative_mask" not in obs:
            return dict(status="unavailable_three_views")
        metrics = diagnostics(obs)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return dict(status="reject_insufficient_evidence")
    return dict(
        status="consistent" if metrics["score"] <= LIMIT else "reject_disagreement",
        limit=LIMIT,
        **metrics,
    )


def repeat_screen(initial, replacement, action):
    """Screen one requested axial replacement on constant-section upright stock.

    Compare connected gaps and repeated depths. The single-bore annulus model
    is unsuitable for multiple cuts. This cannot detect common camera motion.
    """
    from formacad.data.recapture import replace_view

    if type(action) is not int or action not in (1, 2):
        raise ValueError("expected one requested axial repeat")
    opposing.validate_observation(replacement)
    if "negative_mask" not in initial or "negative_mask" not in replacement:
        raise ValueError("expected six views")
    prefix = "" if action == 1 else "negative_"
    expected = replace_view(
        initial, prefix, replacement[prefix + "depth_mm"][2], replacement[prefix + "mask"][2]
    )
    fingerprint = opposing.camera_digest(replacement)
    if fingerprint != opposing.camera_digest(expected) or fingerprint == opposing.camera_digest(
        initial
    ):
        raise ValueError("replace exactly the requested image in the original frame")
    front, rear = replacement["mask"][2], replacement["negative_mask"][2]
    patch = max(_largest(front & ~rear), _largest(rear & ~front))
    common = initial[prefix + "mask"][2] & replacement[prefix + "mask"][2]
    depth = prefix + "depth_mm"
    delta = abs(initial[depth][2, common].astype(float) - replacement[depth][2, common])
    discrepancy = float(np.median(delta)) if len(delta) >= 32 else None
    passed = patch <= LIMIT and discrepancy is not None and discrepancy <= 0.40
    return dict(
        decision="review" if passed else "repeat_or_realign",
        common_pixels=len(delta),
        median_change_mm=discrepancy,
        limit_mm=0.40,
        patch_pixels=patch,
        limit_pixels=LIMIT,
        approved=False,
        manual_review_required=True,
    )
