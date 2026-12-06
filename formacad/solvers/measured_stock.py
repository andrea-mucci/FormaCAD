"""Fit a centered axial cut directly to visible top rays and a measured envelope."""

import numpy as np

from formacad.data import opposing
from formacad.kernel import axial_program
from formacad.solvers import axial_fit


def stock(spans, center, solid, through, diameter, depth):
    return axial_program.validate(
        axial_fit._program(solid, through, center, spans, diameter, depth)
    )


def rescale(obs, draft):
    """Retain predicted ratios and categories while replacing the metric envelope."""
    spans, center = opposing.measure(obs)
    base = np.mean(spans[:2]) if draft["solid"] == "cylinder" else min(spans[:2])
    return stock(
        spans,
        center,
        draft["solid"],
        draft["through"],
        base * draft["diameter"] / min(draft["width"], draft["length"]),
        spans[2] * draft["depth"] / draft["height"],
    )


def predict_solver(obs, draft=None):
    """The optional draft breaks ambiguous ties. Only sensor fields enter the fit."""
    spans, center = map(np.asarray, opposing.measure(obs))
    rays, mask, pitch = axial_fit._top(obs)
    xyz = rays - center
    xy = abs(xyz[:, :2]) / spans[:2]
    corners = (xy.min(1) > 0.38) & (xy.max(1) < 0.48)
    if corners.any():
        solid = "box" if mask[corners].mean() > 0.5 else "cylinder"
    else:
        solid = draft["solid"] if draft else "box"

    # Estimate tilt on an annulus away from the cut and stock edges.
    radial = np.linalg.norm(xyz[:, :2], axis=1)
    scale = min(spans[:2])
    ring = mask & (radial > 0.37 * scale) & (radial < 0.46 * scale)
    if ring.sum() < 6:
        raise ValueError("insufficient top plane evidence")
    design = np.column_stack((xyz[:, :2], np.ones(len(xyz))))
    a, b, top = np.linalg.lstsq(design[ring], xyz[ring, 2], rcond=None)[0]
    axis = np.array([-a, -b, 1])
    axis /= np.linalg.norm(axis)
    depth = (design @ [a, b, top] - xyz[:, 2]) * axis[2]
    below = depth > max(0.45, 0.25 * pitch)
    # A through hole casts an overlap of two displaced apertures. Near-wall
    # returns below the cap still indicate a cut, even when the ray hits a wall.
    cap_xy = xyz[:, :2] - axis[:2] * spans[2] / 2
    radial = np.linalg.norm(cap_xy, axis=1)
    prior = draft["diameter"] / 2 if draft else scale * 0.2
    radius = axial_fit._ray_radius(radial, mask, below, scale * 0.46, prior)
    core = radial < max(0.6 * radius, 0.8 * pitch)
    floors = depth[core & mask & below]
    if core.sum() < 2:
        if draft is None:
            raise ValueError("unresolved opening")
        through, cut = draft["through"], draft["depth"]
    elif len(floors) >= 0.4 * core.sum():
        through, cut = False, float(np.median(floors))
    elif not mask[core].any():
        through, cut = True, spans[2]
    else:
        raise ValueError("ambiguous floor")
    return stock(spans, center, solid, through, 2 * radius, cut)
