"""Select one observable upright family and check the entire six-view fit."""

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkDoubleArray, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance

from formacad.data import camera, mesh_io
from formacad.kernel import pedestal
from formacad.kernel.axial_program import require
from formacad.inspect.review_edit import adapter
from formacad.solvers import route_stock, end_height


def kernel(program):
    return pedestal if program.get("schema") == pedestal.SCHEMA else adapter(program)


def _flat_patch(region, valid, depth, level, sigma):
    # Whole-image scores can hide a small bore. Away from projected rims,
    # a deep return contradicts a planar face. Check voids jointly in _local.
    require(region.sum() >= 20, "unresolved face")
    require(
        not (region & valid & (abs(depth - level) > max(2.0, 5.5 * sigma))).any(),
        "unexplained relief",
    )


def _pedestal(obs, *, sigma):
    # The bottom footprint is a disk. Estimate its area and centroid after
    # closing isolated misses. A raised central disk must sit above a flat rim.
    pitch = float(obs["pitch_mm"])
    rear = obs["negative_mask"][2]
    disk = ndimage.binary_fill_holes(ndimage.binary_closing(rear | obs["mask"][2]))
    require(disk.sum() >= 120 and rear[disk].mean() > 0.79, "insufficient base")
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
    _flat_patch(distance < edge - 1.5, mask, top, high, sigma)
    _flat_patch((distance > edge + 1.5) & (distance < radius - 1.5), mask, top, low, sigma)
    _flat_patch(distance < radius - 1.5, rear, obs["negative_depth_mm"][2], bottom, sigma)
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


def _largest(mask):
    labels, _ = ndimage.label(mask)
    return np.bincount(labels.ravel())[1:].max(initial=0)


def _alignment(obs, program, slopes):
    """Account for small *rigid* pose error. Never warp individual faces."""
    yaw = 0.0
    if program.get("solid") == "box":
        angles = []
        for prefix in camera.VIEWS:
            for axis in (0, 1):
                mask = obs[prefix + "mask"][axis]
                row, col = np.nonzero(mask)
                scale = float(obs["pitch_mm"])
                depth = obs[prefix + "depth_mm"][axis][mask]
                design = np.column_stack((row * scale, col * scale, np.ones(len(row))))
                keep = abs(depth - np.median(depth)) < 2
                require(keep.sum() >= 24, "missing side plane")
                plane = np.linalg.lstsq(design[keep], depth[keep], rcond=None)[0]
                angles.append(plane[0] if axis else -plane[1])
        yaw = np.median(angles)
        require(abs(yaw) <= np.deg2rad(2), "unsupported yaw")
    return Rotation.from_rotvec([slopes[1], -slopes[0], yaw]).as_matrix()


def _registered(obs, program, measurement):
    """Use terminal planes and visible side rays to remove the effect of small tilt.

    A tilted circular silhouette overestimates the radius. Estimate circular
    envelopes from interior wall bands in the common upright frame instead.
    """
    height = measurement["height_mm"]
    require(abs(height - program["height"]) <= 0.5, "inconsistent heights")
    origin = np.asarray(obs["center_mm"])
    center = np.asarray(program["center"], float) - origin
    slopes = measurement["plane_slopes"]
    center[2] = measurement["midplane_intercept_mm"] + center[:2] @ slopes
    rotation = _alignment(obs, program, slopes)
    result = dict(program, height=height)
    if program.get("through"):
        result["depth"] = height
    shift = np.zeros(2)
    if program.get("solid") != "box":
        xyz = (np.vstack(list(end_height.side_points(obs))) - center) @ rotation
        middle = program.get("lower_height", height) - height / 2
        bands = [("width", -height / 2, middle)]
        if "upper_diameter" in program:
            bands.append(("upper_diameter", middle, height / 2))
        for key, lo, hi in bands:
            xy = xyz[(xyz[:, 2] > lo + 0.1 * (hi - lo)) & (xyz[:, 2] < hi - 0.1 * (hi - lo)), :2]
            require(len(xy) >= 24, "insufficient circular wall")
            matrix = np.column_stack((2 * xy, np.ones(len(xy))))
            fit, _, rank, _ = np.linalg.lstsq(matrix, (xy**2).sum(1), rcond=None)
            require(rank == 3, "singular circular wall")
            if key == "width":
                shift = fit[:2]
            result[key] = float(2 * np.median(np.linalg.norm(xy - shift, axis=1)))
        if "length" in result:
            result["length"] = result["width"]
    if "groups" in result:
        groups = {}
        for key, group in result["groups"].items():
            xy = group["offsets"][0]
            offset = (np.array([*xy, height / 2]) @ rotation)[:2] - shift
            groups[key] = dict(group, offsets=[offset.tolist()])
        result["groups"] = groups
    result["center"] = (origin + center + rotation[:, :2] @ shift).tolist()
    return result


def _surface(vertices, faces):
    """Nearest distance to a triangle, including steep walls at depth discontinuities."""
    points = vtkPoints()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    cells = vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(np.asarray(faces, np.int64).ravel(), deep=True))
    mesh = vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    distance = vtkImplicitPolyDataDistance()
    distance.SetInput(mesh)
    return distance


def _signed_distances(distance, axis, pitch, seen, actual):
    row, col = (idx - (seen.shape[-1] - 1) / 2 for idx in np.nonzero(seen))
    points = np.roll(np.column_stack((actual[seen], col * pitch, row * pitch)), axis, axis=1)
    values = vtkDoubleArray()
    distance.EvaluateFunction(numpy_to_vtk(points), values)
    signed = np.zeros_like(actual, dtype=float)
    signed[seen] = np.asarray(values)
    return signed


def _surface_checks(signed, pitch, sigma, seen):
    residual = abs(signed)
    require(np.isfinite(residual).all(), "invalid surface residual")
    # Do not average a contradictory region into thousands of consistent rays.
    # A one-pixel return can be decisive if well beyond noise and sampling error.
    require(residual.max() < 0.55 * pitch + 5.5 * sigma, "unexplained return")
    require(_largest(residual > 0.23 * pitch + 3 * sigma) < 2, "connected relief")
    require(_largest(residual > 0.16 * pitch + 1.9 * sigma) < 6, "coherent surface error")
    # A shallow but coherent displacement may be too small to flag per ray.
    # Bound local mean signed distance, allowing raster error and random noise.
    for width in (5, 9):
        count = ndimage.uniform_filter(seen.astype(float), width, mode="constant") * width**2
        total = ndimage.uniform_filter(signed, width, mode="constant") * width**2
        bound = 0.14 * pitch * count + 5 * sigma * np.sqrt(np.maximum(count, 0))
        require(not ((count >= width**2 / 2) & (abs(total) > bound)).any(), "local surface bias")


def _local(distance, axis, pitch, sigma, seen, actual, opposite, mask, expected):
    signed = _signed_distances(distance, axis, pitch, seen, actual)
    _surface_checks(signed, pitch, sigma, seen)
    _projection(pitch, sigma, seen, actual, opposite, mask, expected)


def _projection(pitch, sigma, seen, actual, opposite, mask, expected):
    # Surface distance alone cannot tell whether a return lies on an occluded
    # face. Allow one pixel of boundary uncertainty for rasterized silhouettes.
    core = ndimage.minimum_filter(mask, 3, mode="constant")
    low = ndimage.minimum_filter(expected, 3)
    high = ndimage.maximum_filter(expected, 3)
    gap = np.maximum(low - actual, actual - high)
    require(_largest(core & seen & (gap > pitch + 3 * sigma)) < 2, "occluded returns")
    require(_largest(seen & ~ndimage.maximum_filter(mask, 3)) == 0, "unexpected silhouette")
    missing = core & ~seen & ~opposite
    require(
        _largest(missing) < 9 and not ndimage.minimum_filter(missing, 2).any(),
        "unexplained opening",
    )
    _projection_support(seen, core)


def _projection_support(seen, core):
    # An opposing hit proves material exists on that ray. Missing data on
    # just one side can therefore be dropout, though blind relief stays unknown.
    require(seen[core].sum() >= 0.75 * core.sum(), "insufficient local support")


def agreement(obs, program, measurement=None):
    measurement = end_height.review(obs) if measurement is None else measurement
    sigma = measurement["estimated_noise_mm"]
    rotation = _alignment(obs, program, measurement["plane_slopes"])
    vertices, faces = kernel(program).build(program).tessellate(0.01, 0.13)
    center = np.asarray(program["center"])
    vertices = (
        (np.asarray([v.toTuple() for v in vertices]) - center) @ rotation.T
        + center
        - obs["center_mm"]
    )
    distance = _surface(vertices, faces)
    triangles = vertices[np.asarray(faces)]
    pitch = float(obs["pitch_mm"])
    frame = dict(center_mm=np.zeros(3), extent_mm=[62 * pitch] * 3)
    scores = []
    for prefix, sign in zip(camera.VIEWS, (1, -1), strict=True):
        depth, mask, _ = mesh_io.depth_views(sign * triangles, frame)
        if sign < 0:
            depth, mask = -depth[:, ::-1, ::-1], mask[:, ::-1, ::-1]
        seen = obs[prefix + "mask"]
        actual = obs[prefix + "depth_mm"]
        opposite = obs["mask" if prefix else "negative_mask"]
        for axis in range(3):
            _local(
                distance,
                axis,
                pitch,
                sigma,
                seen[axis],
                actual[axis],
                opposite[axis],
                mask[axis],
                depth[axis],
            )
        # Descriptive only. A high global score can never override a local refusal.
        close = mask & seen & (abs(depth - actual) <= max(1.0, pitch))
        scores.extend((close.sum((1, 2)) / (mask | seen).sum((1, 2))).tolist())
    return scores


def reconstruct(obs):
    camera.validate_observation(obs)
    require(set(obs) == set(camera.CAMERA_FIELDS), "six registered views required")
    measured = end_height.review(obs)
    candidates = []
    for fit in (_pedestal, route_stock.predict):
        try:
            program = fit(obs, sigma=measured["estimated_noise_mm"])
            program = _registered(obs, program, measured)
            scores = agreement(obs, program, measured)
        except (ValueError, np.linalg.LinAlgError):
            continue
        candidates.append((program, scores))
    require(len(candidates) == 1, "ambiguous or unsupported capture")
    measured["visibility_warning"] = (
        "One-sided missing patches may hide blind features. Check every unread area."
    )
    return (*candidates[0], measured)
