"""Bounded point-to-plane registration, independent fit check and six-view refusal.

No class routing. Use half the rays to fit stock spans and pose. Keep the typed
features (including cut dimensions) fixed. Rebuild in the kernel before testing
the other rays. The final refusal screen always uses the full original capture.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from formacad.data import camera, mesh_io
from formacad.kernel import program
from formacad.kernel.axial_program import require
from formacad.solvers import stock_family

# Fixed in advance. This is a tolerance scale, never an estimated noise level.
SCREEN_MM = 0.40


def _surface(tri):
    # OCCT may emit collapsed pole triangles on cones. VTK can dereference
    # a missing cell when asked for the closest point on a degenerate face.
    require(np.isfinite(tri).all(), "invalid tessellation")
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = np.linalg.norm(np.cross(a, b), axis=1)
    scale = np.maximum((a * a).sum(1), (b * b).sum(1))
    tri = tri[area > 1e-12 * scale]
    require(len(tri) > 0, "no usable triangles")
    return stock_family._surface(tri.reshape(-1, 3), np.arange(tri.size // 3))


def _frame(tri, obs, tilt):
    return (tri - obs["center_mm"]) @ Rotation.from_euler("xy", tilt, degrees=True).as_matrix().T


def _render(centered, obs):
    size = obs["mask"].shape[-1]
    frame = dict(center_mm=np.zeros(3), extent_mm=[(size - 2) * float(obs["pitch_mm"])] * 3)
    front, visible, _ = mesh_io.depth_views(centered, frame, resolution=size)
    back, rear, _ = mesh_io.depth_views(-centered, frame, resolution=size)
    return np.concatenate([front, -back[:, ::-1, ::-1]]), np.concatenate(
        [visible, rear[:, ::-1, ::-1]]
    )


def images(tri, obs, tilt):
    return _render(_frame(tri, obs, tilt), obs)


def observed(obs):
    return tuple(
        np.concatenate([obs[p + name] for p in camera.VIEWS]) for name in ("depth_mm", "mask")
    )


def _partition(size):
    row, col = np.indices((size, size))
    return (row + col) % 2 == 0


def _points(depth, seen, fit, pitch):
    # Equal budget per view. No validation ray participates in registration.
    parts = []
    center = (fit.shape[0] - 1) / 2
    for axis, (plane, mask) in enumerate(zip(depth, seen, strict=True)):
        row, col = np.nonzero(mask & fit)
        require(len(row) >= 12, "too few registration rays")
        select = np.linspace(0, len(row) - 1, min(160, len(row)), dtype=int)
        row, col = row[select], col[select]
        xyz = np.column_stack((plane[row, col], (col - center) * pitch, (row - center) * pitch))
        parts.append(np.roll(xyz, axis % 3, axis=1))
    return np.vstack(parts)


def _align(code, tri, obs, points, iterations):
    """Robust anisotropic ICP in stock coordinates using exact closest triangle points.

    Axis scales approximate surface motion for the linearization only. The trial
    applies those scales to stock dimensions, never to the measured rays or cuts.
    """
    origin = np.asarray(code[-1][1:], float)
    center = origin - obs["center_mm"]
    yaw = code[-2][1] if code[-2][0] == "yaw" else 0.0
    base = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    local = (tri - origin) @ base
    distance = _surface(local)
    radius = np.maximum(np.ptp(local, axis=(0, 1)) / 2, 1.0)
    box = code[0][0] == "box"
    groups = np.eye(3) if box else np.array([[1, 0], [1, 0], [0, 1]])
    params = np.zeros(6 + groups.shape[1])
    nearest = [0.0] * 3

    def transform():
        rotation = Rotation.from_euler("xyz", params[3:6], degrees=True).as_matrix()
        return rotation @ base, 1 + groups @ params[6:] / radius

    for _ in range(iterations):
        rot, scales = transform()
        query = ((points - center - params[:3]) @ rot) / scales
        match = np.empty_like(query)
        for i, point in enumerate(query):
            distance.EvaluateFunctionAndGetClosestPoint(point, nearest)
            match[i] = nearest
        surface = (match * scales) @ rot.T
        delta = points - center - params[:3] - surface
        length = np.linalg.norm(delta, axis=1)
        normal = delta / np.maximum(length[:, None], 1e-8)
        # Near zero tilt, world-axis infinitesimal rotations approximate Euler increments.
        angular = np.deg2rad(np.cross(surface, normal))
        if not yaw:
            angular[:, 2] = 0
        spans = ((normal @ rot) * match / radius) @ groups
        jac = np.column_stack((normal, angular, spans))
        weight = 1 / (1 + (length / 1.5) ** 2)
        weighted = jac.T * weight
        update = np.linalg.solve(weighted @ jac + np.eye(len(params)), weighted @ length)
        params[:3] = np.clip(params[:3] + update[:3], -2, 2)
        params[3:6] = np.clip(params[3:6] + update[3:6], -2, 2)
        params[6:] = np.clip(params[6:] + update[6:], -3, 3)
        if np.max(np.abs(update)) < 0.002:
            break

    scales = transform()[1]
    trial = [row.copy() for row in code]
    axes = dict(width=0, length=1, height=2, upper_diameter=0, lower_height=2)
    for i, name in enumerate(program.SPEC[code[0][0]], 1):
        if name in axes:
            trial[0][i] = float(code[0][i] * scales[axes[name]])
    if yaw:
        trial[-2][1] = float(yaw + params[5])
    tilt = params[3:5].tolist()
    inverse = Rotation.from_euler("xy", tilt, degrees=True).inv()
    trial[-1][1:] = (obs["center_mm"] + inverse.apply(center + params[:3])).tolist()
    return trial, tilt


def _held_error(actual, seen, prediction, check):
    """Worst local mean and average over local windows on held rays only.

    Penalize unexpected hits and shared missing material. A one-sided miss
    carries no depth information. Log compression bounds the influence of rims.
    """
    depth, mask = prediction
    opposite = np.roll(seen, 3, axis=0)
    missing = ~seen & ~opposite & mask
    gap = np.where(seen & mask, np.log1p(np.abs(depth - actual)), 0.0)
    gap[missing | (seen & ~mask)] = 4.0
    windows = ndimage.uniform_filter(np.where(check, gap, 0.0), (1, 7, 7), mode="constant")
    return float(windows.max()), float(windows.mean())


def _verify(centered, obs, rendered, actual, seen):
    pitch = float(obs["pitch_mm"])
    expected, masks = rendered
    require(actual.shape[0] == 6, "six views required")
    # Reject obvious contradictions before expensive closest-triangle queries.
    for i in range(6):
        require(int(masks[i].sum()) >= 12, "insufficient projection")
        stock_family._projection(
            pitch, SCREEN_MM, seen[i], actual[i], seen[(i + 3) % 6], masks[i], expected[i]
        )
    distance = _surface(centered)
    for i in range(6):
        stock_family._local(
            distance,
            i % 3,
            pitch,
            SCREEN_MM,
            seen[i],
            actual[i],
            seen[(i + 3) % 6],
            masks[i],
            expected[i],
        )


def verify(code, obs, tilt=(0, 0)):
    """Raise on unexplained geometry. A pass permits human inspection only."""
    camera.validate_observation(obs)
    require("negative_mask" in obs, "six views required")
    require(np.shape(tilt) == (2,) and np.all(np.abs(tilt) <= 2), "invalid pose")
    centered = _frame(program.triangles(code), obs, tilt)
    _verify(centered, obs, _render(centered, obs), *observed(obs))


def refine(code, obs, iterations=6):
    camera.validate_observation(obs)
    require("negative_mask" in obs, "six views required")
    original = program.triangles(code)
    actual, seen = observed(obs)
    fit = _partition(seen.shape[-1])
    centered = _frame(original, obs, (0, 0))
    rendered = _render(centered, obs)
    initial, mean = _held_error(actual, seen, rendered, ~fit)
    selected = code
    info = dict(
        initial=initial,
        final=initial,
        initial_mean=mean,
        final_mean=mean,
        tilt_deg=[0.0, 0.0],
        fit_accepted=False,
    )
    try:
        points = _points(actual, seen, fit, float(obs["pitch_mm"]))
        trial, tilt = _align(code, original, obs, points, iterations)
        # A better camera angle alone cannot justify changing the CAD dimensions.
        aligned = _frame(original, obs, tilt)
        aligned_render = _render(aligned, obs)
        aligned_loss, aligned_mean = _held_error(actual, seen, aligned_render, ~fit)
        info.update(pose_only=aligned_loss, pose_only_mean=aligned_mean)
        if aligned_loss < initial and aligned_mean <= mean:
            centered, rendered = aligned, aligned_render
            info.update(final=aligned_loss, final_mean=aligned_mean, tilt_deg=tilt)
        proposed = _frame(program.triangles(trial), obs, tilt)
        prediction = _render(proposed, obs)
        loss, average = _held_error(actual, seen, prediction, ~fit)
        if (
            trial != code
            and loss < min(initial, aligned_loss)
            and average <= min(mean, aligned_mean)
        ):
            centered, rendered, selected = proposed, prediction, trial
            info.update(final=loss, final_mean=average, tilt_deg=tilt, fit_accepted=True)
    except Exception:
        # A failed fit cannot replace the original. Still verify the returned draft.
        info["fit_error"] = True
    try:
        _verify(centered, obs, rendered, actual, seen)
        info.update(accepted=True)
    except Exception:
        info.update(accepted=False)
    return selected, info
