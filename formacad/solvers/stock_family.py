"""Select one observable upright family and check the entire six-view fit."""

import numpy as np
from scipy import ndimage

from formacad.data import camera, mesh_io
from formacad.kernel import pedestal
from formacad.kernel.axial_program import require
from formacad.inspect.review_edit import adapter
from formacad.solvers import route_stock, end_height


def kernel(program):
    return pedestal if program.get("schema") == pedestal.SCHEMA else adapter(program)


def _flat_patch(region, valid, depth, level):
    # Whole-image scores can hide a small bore. Away from projected rims,
    # a deep return contradicts a planar face. A connected void can be a
    # through opening or local dropout. In either case request inspection.
    require(region.sum() >= 20, "unresolved face")
    require(not (region & valid & (abs(depth - level) > 1.2)).any(), "unexplained relief")
    labels, _ = ndimage.label(region & ~valid)
    require(np.bincount(labels.ravel())[1:].max(initial=0) < 7, "unexplained opening")


def _pedestal(obs):
    # The bottom footprint is a disk. Estimate its area and centroid after
    # closing isolated misses. A raised central disk must sit above a flat rim.
    pitch = float(obs["pitch_mm"])
    rear = obs["negative_mask"][2]
    disk = ndimage.binary_fill_holes(ndimage.binary_closing(rear))
    require(disk.sum() >= 120 and rear[disk].mean() > 0.85, "insufficient base")
    y, x = np.indices(disk.shape)
    cx, cy = x[disk].mean(), y[disk].mean()
    radius = np.sqrt(disk.sum() / np.pi)
    radial = np.hypot(x - cx, y - cy) / radius
    top = obs["depth_mm"][2]
    mask = obs["mask"][2]
    inner = mask & (radial < 0.24)
    outer = mask & (radial > 0.77) & (radial < 0.92)
    require(min(inner.sum(), outer.sum()) >= 20, "missing tier")
    high, low = np.median(top[inner]), np.median(top[outer])
    bottom = np.median(obs["negative_depth_mm"][2][rear])
    require(high - low > 2 and low - bottom > 2, "no raised disk")
    # Interpolate across dropped rays by locally voting for the upper level.
    upper = mask & (top > (high + low) / 2)
    votes = ndimage.convolve(2 * upper.astype(int) - mask.astype(int), np.ones((3, 3), int))
    area = (upper | (~mask & (votes > 0) & disk)).sum()
    distance = radial * radius
    edge = np.sqrt(area / np.pi)
    _flat_patch(distance < edge - 1.5, mask, top, high)
    _flat_patch((distance > edge + 1.5) & (distance < radius - 1.5), mask, top, low)
    _flat_patch(distance < radius - 1.5, rear, obs["negative_depth_mm"][2], bottom)
    center = np.asarray(obs["center_mm"]) + [
        (cx - 31.5) * pitch,
        (cy - 31.5) * pitch,
        (high + bottom) / 2,
    ]
    return pedestal.validate(
        dict(
            schema=pedestal.SCHEMA,
            center=center.tolist(),
            width=float(2 * radius * pitch),
            upper_diameter=float(2 * np.sqrt(area / np.pi) * pitch),
            height=float(high - bottom),
            lower_height=float(low - bottom),
        )
    )


def agreement(obs, program):
    vertices, faces = kernel(program).build(program).tessellate(0.01, 0.13)
    triangles = np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)] - obs["center_mm"]
    pitch = float(obs["pitch_mm"])
    frame = dict(center_mm=np.zeros(3), extent_mm=[62 * pitch] * 3)
    scores = []
    for prefix, sign in zip(camera.VIEWS, (1, -1), strict=True):
        depth, mask, _ = mesh_io.depth_views(sign * triangles, frame)
        if sign < 0:
            depth, mask = -depth[:, ::-1, ::-1], mask[:, ::-1, ::-1]
        seen = obs[prefix + "mask"]
        close = mask & seen & (abs(depth - obs[prefix + "depth_mm"]) <= max(1.0, pitch))
        scores.extend((close.sum((1, 2)) / (mask | seen).sum((1, 2))).tolist())
    require(min(scores) >= 0.74, "inconsistent projection")
    return scores


def reconstruct(obs):
    camera.validate_observation(obs)
    require(set(obs) == set(camera.CAMERA_FIELDS), "six registered views required")
    measured = end_height.measure(obs)
    candidates = []
    for fit in (_pedestal, route_stock.predict):
        try:
            program = fit(obs)
            height = measured["height_mm"]
            require(abs(height - program["height"]) <= 0.5, "inconsistent heights")
            program = dict(program, height=height)
            if program.get("through"):
                program["depth"] = height
            scores = agreement(obs, program)
        except (ValueError, np.linalg.LinAlgError):
            continue
        candidates.append((program, scores))
    require(len(candidates) == 1, "ambiguous or unsupported capture")
    return (*candidates[0], measured)
