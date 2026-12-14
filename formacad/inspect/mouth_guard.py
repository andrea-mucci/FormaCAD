"""Observation-only veto on a supported offset pass.

A depth jump near the boundary of a projected opening can indicate a subpixel
shift. Require both a substantial number of contradictory returns and a
coherent same-sign cluster on the same opening, including on repeated cuts.
A dropped or occluded ray provides no depth evidence.
"""

import numpy as np
from scipy import ndimage

from formacad.solvers import gated_search


def _connected(mask):
    if not mask.any():
        return 0
    labels, _ = ndimage.label(mask, np.ones((3, 3), bool))
    return int(np.bincount(labels.ravel())[1:].max(initial=0))


def measure(scene, draft, inspection):
    """Check the same final draft without rendering, fitting or consulting labels.

    A pass only permits the existing routing policy to proceed. Preserve all
    of its refusals and questions. Report maxima across pattern instances.
    """
    result = dict(reason="unavailable", run_px=0, disagreements=0)
    if inspection.get("supported_verifiers", {}).get("offset") != "pass":
        return result
    offsets = np.asarray(inspection.get("offsets_mm", []), float)
    noise = np.asarray(inspection.get("noise_estimates_mm", []), float)
    if (
        offsets.shape != (6,)
        or noise.shape != (6,)
        or not np.isfinite(offsets).all()
        or not np.isfinite(noise).all()
        or (noise <= 0).any()
    ):
        return result

    depths, masks = draft.image
    blocked = False
    for _, _, view, area in gated_search.footprints(scene, draft, 1.25):
        valid = scene.seen[view] & masks[view] & area
        raw = scene.depth[view] - depths[view]
        residual = raw - offsets[view]
        if not np.isfinite(residual[valid]).all():
            return result
        # As in S1, require a >1.5 mm discrepancy on the original rays.
        # Also require it after correcting the view bias and accounting for noise.
        bad = valid & (abs(raw) > 1.5) & (abs(residual) > max(1.5, 5 * noise[view]))
        count = int(bad.sum())
        run = max(_connected(bad & (residual > 0)), _connected(bad & (residual < 0)))
        result["disagreements"] = max(result["disagreements"], count)
        result["run_px"] = max(result["run_px"], run)
        blocked |= run >= 6 and count >= 18

    result["reason"] = "rim disagreement" if blocked else "pass"
    return result
