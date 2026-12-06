"""Compare a reopened STEP proposal with independently registered axial observations."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

import formacad.eval.loft_scores as loft_scores_module
import formacad.solvers.channel_repair as channel_repair_module
from formacad.eval.occupancy_benchmark import digest
from formacad.data.mesh_io import SIDE, check, depth_views


def holes(shadow):
    # A diagonal connection to the exterior is ambiguous. Do not count it as enclosed.
    connected = np.ones((3, 3), bool)
    air = ndi.binary_fill_holes(shadow, structure=connected) & ~shadow
    return ndi.label(air, connected)


def match(observed, rendered):
    """Maximum number of one-to-one matches with at least half union overlap."""
    a, b = map(np.asarray, (observed, rendered))
    check(
        a.dtype == b.dtype == bool and a.ndim == 2 and a.shape == b.shape and a.size,
        "expected equally sized Boolean masks",
    )
    x, n = holes(a)
    y, m = holes(b)
    pairs = np.bincount((x * (m + 1) + y).ravel(), minlength=(n + 1) * (m + 1))
    pairs = pairs.reshape(n + 1, m + 1)
    inter = pairs[1:, 1:]
    union = pairs.sum(1)[1:, None] + pairs.sum(0)[None, 1:] - inter
    overlap = inter / union
    eligible = overlap >= 0.5
    i, j = linear_sum_assignment(eligible * (min(n, m) + 1) + overlap, maximize=True)
    keep = eligible[i, j]
    matched = overlap[i, j][keep].tolist()

    def unmatched(labels, used):
        # Zero-based half-open pixel bounds, in row then column order.
        used = set(used)
        return [
            [[s.start, s.stop] for s in box]
            for k, box in enumerate(ndi.find_objects(labels))
            if k not in used
        ]

    return dict(
        observed=n,
        rendered=m,
        matched=len(matched),
        missed=n - len(matched),
        extra=m - len(matched),
        matched_iou=matched,
        missed_boxes=unmatched(x, i[keep]),
        extra_boxes=unmatched(y, j[keep]),
    )


def compare(arrays, tri):
    center, pitch, mask, depth = (
        np.asarray(arrays[k]) for k in ("center_mm", "pitch_mm", "mask", "depth_mm")
    )
    check(
        center.shape == (3,)
        and np.isfinite(center).all()
        and pitch.shape == ()
        and np.isfinite(pitch)
        and pitch > 0,
        "invalid camera frame",
    )
    check(
        mask.dtype == bool
        and mask.shape == depth.shape == (3, SIDE, SIDE)
        and mask.any((1, 2)).all()
        and np.isfinite(depth[mask]).all(),
        "invalid axial capture",
    )
    # Never recenter or rescale a proposal to fit the camera.
    d, m, _ = depth_views(tri, dict(center_mm=center, extent_mm=[float(pitch) * (SIDE - 2)] * 3))
    views = {}
    for k, axis in enumerate("xyz"):
        common = mask[k] & m[k]
        error = np.abs(depth[k][common].astype(float) - d[k][common])
        views[axis] = dict(
            **match(mask[k], m[k]),
            silhouette_iou=float(common.sum() / (mask[k] | m[k]).sum()),
            depth_mae_mm=float(error.mean()) if error.size else None,
        )
    conflicts = [a for a, v in views.items() if v["missed"] or v["extra"]]
    return dict(
        review_required=True,
        views=views,
        conflicting_views=conflicts,
        request=(
            "Confirm opening positions or provide sections for the marked views."
            if conflicts
            else None
        ),
    )


def review(source, step):
    before = [digest(p) for p in (source, step)]
    tri = loft_scores_module.triangles(channel_repair_module.reopen(step))
    with np.load(source, allow_pickle=False) as arrays:
        result = compare(arrays, tri)
    check(before == [digest(p) for p in (source, step)], "inputs changed during review")
    return dict(capture=before[0], step=before[1], **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "step", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = review(args.source, args.step)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"loft19_eval": "loft_scores_module", "repair29": "channel_repair_module"}
)
