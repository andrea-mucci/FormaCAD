"""One-way vetoes for drafts already accepted by the native mouth guard.

Only native observations and the posed draft enter. Missing evidence is a
reason to request another observation, never evidence for a new operation.
"""

import numpy as np
from scipy import ndimage

from formacad.data import readable
from formacad.solvers import gated_search, surface_fit

# Pixel centres within a four-pixel-diameter disk, centred between samples.
_DISK = np.hypot(*np.ogrid[-1.5:2, -1.5:2]) <= 2


def _blind_axes(seen, masks):
    """Allow a pixel of silhouette error. Exclude expected through holes."""
    # Opposing rays share a pixel grid: camera.render stores both extrema
    # at the same indices and program_fit.observed retains their order.
    core = ndimage.minimum_filter(masks[:3] & masks[3:], (1, 3, 3), mode="constant")
    blind = core & ~seen[:3] & ~seen[3:]
    disks = ndimage.minimum_filter(blind, footprint=_DISK[None], mode="constant")
    return int(disks.any(axis=(1, 2)).sum())


def _rim_conflict(mouth, gap, valid, sigma, kind):
    """A rounded pocket can leave extra depth beyond several slot corners.

    The opposite sign is expected when a rectangular pocket is proposed.
    A single shifted edge or end alone is insufficient.
    """
    if not mouth.any():
        return False
    margin = max(1.5, 5 * sigma)
    if kind == "slot":
        band = ndimage.binary_dilation(mouth, iterations=2) & ~mouth
        bad = band & valid & (gap > margin)
    else:
        band = mouth & ~ndimage.binary_erosion(mouth, iterations=2)
        bad = band & valid & (gap < -margin)
    if bad.sum() < 8:
        return False
    cy, cx = np.mean(np.argwhere(mouth), axis=0)
    y, x = np.nonzero(bad)
    counts = np.bincount(2 * (y > cy) + (x > cx))
    return bool((counts >= 2).sum() >= 3)


def _pilot_conflict(scene, draft, row, view, valid, gap, sigma):
    """Test depth contrast within a nominally flat, blind pilot.

    Back-project drafted hits to measure radius in the tool's transverse
    plane even on a tilted side face. Omit the outermost 10% near the wall.
    A constant depth offset cancels in the contrast of medians.
    """
    y, x = np.nonzero(valid)
    depth = draft.image[0][view, y, x]
    origin = (valid.shape[0] - 1) / 2
    pitch = float(scene.obs["pitch_mm"])
    points = np.column_stack((depth, (x - origin) * pitch, (y - origin) * pitch))
    axis = view % 3
    stock = surface_fit._local(
        np.roll(points, axis, axis=1), draft.code, scene.obs["center_mm"], draft.tilt
    )
    uv = np.delete(stock, axis, axis=1) - row[2:4]
    radius = np.linalg.norm(uv, axis=1) / (row[4] / 2)
    inner = gap[y, x][radius <= 0.4]
    outer = gap[y, x][(radius >= 0.65) & (radius <= 0.9)]
    if len(inner) < 3 or len(outer) < 6:
        return False
    # Gaussian standard error approximation for the two sample medians.
    # This is a screening threshold, not calibrated under correlated noise.
    error = sigma * np.sqrt(np.pi / 2 * (1 / len(inner) + 1 / len(outer)))
    return bool(np.median(inner) - np.median(outer) > max(0.55, 5 * error))


def measure(scene, draft, inspection):
    """Call only after a mouth guard pass. No outcome grants a new return."""
    result = dict(
        reason="unavailable",
        contradiction=False,
        blind_axes=0,
        weak_mouths=0,
        obscured_mouths=0,
        rim_conflicts=0,
        pilot_conflicts=0,
    )
    if inspection.get("supported_verifiers", {}).get("offset") != "pass":
        return result
    offsets = np.asarray(inspection.get("offsets_mm", []), float)
    noise = np.asarray(inspection.get("noise_estimates_mm", []), float)
    tilt = np.asarray(draft.tilt, float)
    depths, masks = draft.image
    if (
        offsets.shape != (6,)
        or noise.shape != (6,)
        or tilt.shape != (3,)
        or masks.shape != depths.shape
        or masks.shape != scene.seen.shape
        or masks.shape != scene.depth.shape
        or masks.ndim != 3
        or masks.shape[0] != 6
        or masks.shape[1] != masks.shape[2]
        or masks.dtype != bool
        or scene.seen.dtype != bool
        or not masks.any(axis=(1, 2)).all()
        or not scene.seen.any(axis=(1, 2)).all()
        or not np.isfinite(tilt).all()
        or not np.isfinite(offsets).all()
        or not np.isfinite(noise).all()
        or (noise <= 0).any()
        or not np.isfinite(scene.depth[scene.seen]).all()
        or not np.isfinite(depths[masks]).all()
    ):
        return result
    # The stock fitter bounds each tilt axis at two degrees. A fit at the
    # edge of the ordinary acquisition envelope has no slack for tilt error.
    if np.hypot(*tilt[:2]) >= 2:
        return dict(result, reason="tilt limit")
    result["blind_axes"] = _blind_axes(scene.seen, masks)
    _, groups, _ = readable.split(draft.code)
    rows = (row for group in groups for row in readable.copies(group))
    for row, (_, _, view, mouth) in zip(
        rows, gated_search.footprints(scene, draft, 1), strict=True
    ):
        expected = masks[view] & ndimage.maximum_filter(mouth, 3, mode="constant")
        valid = scene.seen[view] & masks[view]
        # Include the one-pixel collar so that a through bore needs observed
        # material around it, not fictitious depth returns from its interior.
        hits = (expected & valid).sum()
        total = expected.sum()
        result["weak_mouths"] += int(not total or 2 * hits < total)
        result["obscured_mouths"] += int(not total or 4 * hits < total)
        sign = 1 if view < 3 else -1
        gap = sign * (depths[view] - scene.depth[view] + offsets[view])
        if row[0] in ("slot", "pocket"):
            result["rim_conflicts"] += int(_rim_conflict(mouth, gap, valid, noise[view], row[0]))
        if row[0] in gated_search.STEPS and row[5] > 0:
            result["pilot_conflicts"] += int(
                _pilot_conflict(scene, draft, row, view, valid & mouth, gap, noise[view])
            )

    result["contradiction"] = bool(result["rim_conflicts"] or result["pilot_conflicts"])
    # Ordinary dropout can hide a disk on one axis. Require independent
    # projections or additional evidence of weak local coverage. Near-total
    # loss of the rays at an opening warrants another look by itself.
    if result["pilot_conflicts"]:
        result["reason"] = "pilot slope"
    elif result["rim_conflicts"]:
        result["reason"] = "rim shape"
    elif result["obscured_mouths"] or (result["weak_mouths"] and result["blind_axes"]):
        result["reason"] = "mouth support"
    elif result["blind_axes"] >= 2:
        result["reason"] = "blind patch"
    else:
        result["reason"] = "pass"
    return result
