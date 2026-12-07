"""Review-only routing of six registered views of upright, vertically bored stock.

Every cut is independent. Equal measurements cannot establish design intent.
Only a single centered plain cut implies the axial schema's centering constraint.
No learned weights, source program or generator metadata enter predict().
"""

import numpy as np
from scipy.spatial import QhullError

from formacad.data import camera
from formacad.inspect import cut_dimensions
from formacad.kernel import axial_program, compound_stock
from formacad.kernel.axial_program import require
from formacad.models import cut_recognition


def _stock(obs, sigma):
    spans, center = camera.measure(obs)
    require("negative_mask" in obs, "six registered views required")
    pitch = float(obs["pitch_mm"])
    relative = center - obs["center_mm"]
    grid = (np.arange(64) - 31.5) * pitch
    x, y = np.meshgrid(grid - relative[0], grid - relative[1])
    mask = obs["mask"][2] | obs["negative_mask"][2]
    # Compare complete silhouettes. Allow boundary aliasing and scattered dropout.
    candidates = []
    for solid in ("box", "cylinder"):
        if solid == "box":
            clearance = np.minimum(spans[0] / 2 - abs(x), spans[1] / 2 - abs(y))
        else:
            if abs(spans[0] - spans[1]) > 0.5 + sigma:
                continue
            clearance = spans[:2].mean() / 2 - np.hypot(x, y)
        # Missing pixels can be through cuts. Determine the exterior from the
        # outer band, then check both end faces against the actual predicted cuts.
        band = (clearance > pitch) & (clearance < 3 * pitch)
        if band.any() and mask[band].mean() > 0.8 and not mask[clearance < -pitch].any():
            candidates.append((solid, clearance))
    require(len(candidates) == 1, "ambiguous or unsupported stock outline")
    solid, clearance = candidates[0]
    if solid == "cylinder":
        spans[:2] = spans[:2].mean()
    for prefix in camera.VIEWS:
        masks = obs[prefix + "mask"]
        require(
            not (masks[:, [0, -1]].any() or masks[:, :, [0, -1]].any()),
            "recapture unclipped stock",
        )
        for axis in (0, 1):
            # For each side ray verify the expected cylindrical or planar wall.
            rows, cols = np.nonzero(masks[axis])
            along = obs[prefix + "depth_mm"][axis, rows, cols] - relative[axis]
            z = grid[rows if axis == 0 else cols] - relative[2]
            other = grid[cols if axis == 0 else rows] - relative[1 - axis]
            outward = -along if prefix else along
            extent = np.hypot(along, other) if solid == "cylinder" else outward
            valid = (
                (abs(extent - spans[axis] / 2) <= (max(1, 3 * sigma) + (pitch if sigma else 0)))
                & (outward > 0)
                & (abs(other) <= spans[1 - axis] / 2 + pitch)
                & (abs(z) <= spans[2] / 2 + pitch)
            )
            require(
                valid.sum() >= 24
                and valid.mean() >= 0.90
                and min(z) <= -spans[2] / 2 + 2 * pitch
                and max(z) >= spans[2] / 2 - 2 * pitch,
                "inconsistent or incomplete side views",
            )
    width, length, height = spans.tolist()
    stock = dict(solid=solid, center=center.tolist(), width=width, length=length, height=height)
    return stock, (x, y, clearance, relative[2], pitch)


def _ends(obs, stock, groups, frame, sigma):
    x, y, clearance, middle, pitch = frame
    for prefix in camera.VIEWS:
        expected = clearance > pitch
        for group in groups.values():
            if prefix and group["depth"] != "through":
                continue
            dx, dy = group["offsets"][0]
            rim = group if prefix else group["counterbore"] or group
            expected &= np.hypot(x - dx, y - dy) > rim["diameter"] / 2 + pitch
        height = middle + (-1 if prefix else 1) * stock["height"] / 2
        observed = obs[prefix + "mask"][2] & (
            abs(obs[prefix + "depth_mm"][2] - height) <= max(1, 3 * sigma) + (pitch if sigma else 0)
        )
        require(
            expected.sum() >= 24 and observed[expected].mean() >= (0.75 if sigma else 0.85),
            "incomplete end face or unexplained recess",
        )


def _fit(obs, labels, sigma=0.0):
    stock, frame = _stock(obs, sigma)
    try:
        tokens, positions = cut_recognition.located_regions(obs, sigma=sigma)
    except (QhullError, np.linalg.LinAlgError) as error:
        raise ValueError("insufficient cap evidence") from error
    require(1 <= len(tokens) <= 3, "expected one to three distinct openings")
    if labels is None:
        labels = cut_recognition.solve(tokens, sigma=sigma)[0]
    require(
        len(labels) == len(tokens)
        and all(isinstance(v, (int, np.integer)) and 0 <= v <= 3 for v in labels),
        "expected one profile per opening",
    )
    values = cut_dimensions.measure(
        obs, positions, tokens, labels, allow_rim_returns=True, sigma=sigma
    )
    groups = {}
    for index, (xy, profile, label) in enumerate(zip(positions, values, labels, strict=True)):
        step = None
        if label & 2:
            step = dict(
                diameter=profile["counterbore.diameter"], depth=profile["counterbore.depth"]
            )
        groups[f"cut_{index}"] = dict(
            diameter=profile["diameter"],
            depth="through" if label & 1 else profile["depth"],
            counterbore=step,
            offsets=[(xy - stock["center"][:2]).tolist()],
        )
    _ends(obs, stock, groups, frame, sigma)
    if len(groups) == 1:
        cut = groups["cut_0"]
        require(
            cut["counterbore"] is None
            and np.linalg.norm(cut["offsets"][0]) <= (1 + 0.02 * stock["height"] if sigma else 1),
            "single cut must be centered and plain",
        )
        through = cut["depth"] == "through"
        return axial_program.validate(
            dict(
                stock,
                through=through,
                diameter=cut["diameter"],
                depth=stock["height"] if through else cut["depth"],
            )
        )
    return compound_stock.validate(dict(stock, schema=compound_stock.SCHEMA, groups=groups))


def predict(obs, *, sigma=0.0):
    """Return an unapproved editable hypothesis or raise ValueError for recapture."""
    return _fit(obs, None, sigma)


def from_labels(obs, labels):
    """Comparison hook. Replace only the ordered profile decisions in the same fit."""
    return _fit(obs, tuple(labels))
