"""Bounded point-to-plane registration, independent fit check and six-view refusal.

Use half the rays to fit continuous dimensions and pose at fixed structure.
Limit each change to four units. Rebuild in the kernel before testing
the other rays. The final refusal screen always uses the full original capture.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from formacad.data import camera, mesh_io
from formacad.kernel import program
from formacad.kernel.axial_program import require
from formacad.kernel.deadline import bounded
from formacad.solvers import stock_family, surface_fit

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
    return (tri - obs["center_mm"]) @ Rotation.from_euler(
        "xyz"[: len(tilt)], tilt, degrees=True
    ).as_matrix().T


def _render(centered, obs):
    size = obs["mask"].shape[-1]
    frame = dict(center_mm=np.zeros(3), extent_mm=[(size - 2) * float(obs["pitch_mm"])] * 3)
    if size == 128:
        return observed(
            camera.render(centered, dict(center_mm=np.zeros(3), pitch_mm=obs["pitch_mm"]))
        )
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


def _held_windows(actual, seen, prediction, check):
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
    return windows


def _held_error(actual, seen, prediction, check):
    windows = _held_windows(actual, seen, prediction, check)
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


def _registered(original, trial, center, tilt):
    """Separate small rigid registration errors from actual placement edits.

    The fit estimates pose about the camera center. Express it in world coordinates
    and prefer the smallest CAD placement change consistent with up to 1 mm of
    registration translation and 2 degrees of rotation. No truth pose is supplied.
    """
    rows = [r.copy() for r in trial]
    rot = Rotation.from_euler("xyz", tilt, degrees=True)
    target = rot.apply(np.asarray(rows[-1][1:]) - center) + center
    if rows[-2][0] == "yaw":
        delta = rows[-2][1] - original[-2][1]
        angle = np.clip(delta, -2, 2)
        rot = rot * Rotation.from_euler("z", angle, degrees=True)
        rows[-2][1] = float(rows[-2][1] - angle)
    vector = rot.as_rotvec()
    rot = Rotation.from_rotvec(vector / max(1.0, np.linalg.norm(vector) / np.deg2rad(2)))
    if rot.magnitude() < np.deg2rad(0.005):
        rot = Rotation.identity()
    start = np.asarray(original[-1][1:])
    shift = target - rot.apply(start)
    shift /= max(1.0, np.linalg.norm(shift))
    if np.linalg.norm(shift) < 0.005:
        shift[:] = 0
    move = rot.inv().apply(target - shift)
    rows[-1][1:] = np.clip(move, start - 4, start + 4).tolist()
    # Suppress sub-resolution numerical motion, particularly at silhouette ties.
    for i, j, _ in surface_fit.variables(original):
        if abs(rows[i][j] - original[i][j]) < 0.005:
            rows[i][j] = original[i][j]
    return rows, rot.as_euler("xyz", degrees=True).tolist(), shift.tolist()


def _world_frame(tri, obs, tilt, shift):
    return (
        Rotation.from_euler("xyz", tilt, degrees=True).apply(tri.reshape(-1, 3)).reshape(tri.shape)
        + shift
        - obs["center_mm"]
    )


def _candidate(code, trial, tilt, obs, actual, seen, fit):
    trial, tilt, shift = _registered(code, trial, obs["center_mm"], tilt)
    # Approximate distance fitting can move an already accurate edge. Compare a
    # cut-only edit at the same registration against the full edit on fit rays.
    local = [row.copy() for row in code]
    for i, row in enumerate(trial):
        if row[0] in (*program.CUTS, *program.PATTERNS):
            local[i] = row
    choices = []
    for candidate in [trial, local] if local != trial else [trial]:
        try:
            tri = _world_frame(program.triangles(candidate), obs, tilt, shift)
            image = _render(tri, obs)
            worst, mean = _held_error(actual, seen, image, fit)
            choices.append((worst + mean, candidate, tri, image))
        except Exception:
            continue
    require(choices, "no executable trial")
    _, candidate, tri, image = min(choices, key=lambda item: item[0])
    return candidate, tri, image, tilt, shift


def verify(code, obs, tilt=(0, 0), shift=None):
    """Raise on unexplained geometry. A pass permits human inspection only."""
    camera.validate_observation(obs)
    require("negative_mask" in obs, "six views required")
    require(np.shape(tilt) in ((2,), (3,)) and np.all(np.abs(tilt) <= 2), "invalid pose")
    tri = program.triangles(code)
    if shift is None:
        centered = _frame(tri, obs, tilt)
    else:
        require(
            len(tilt) == 3 and np.shape(shift) == (3,) and np.linalg.norm(shift) <= 1 + 1e-10,
            "invalid world registration",
        )
        centered = _world_frame(tri, obs, tilt, shift)
    _verify(centered, obs, _render(centered, obs), *observed(obs))


def _refine(code, obs, iterations, *, tie_break=None):
    camera.validate_observation(obs)
    require("negative_mask" in obs, "six views required")
    original = program.triangles(code)
    actual, seen = observed(obs)
    fit = _partition(seen.shape[-1])
    centered = _frame(original, obs, (0, 0))
    rendered = _render(centered, obs)
    unaligned_render = rendered
    initial, mean = _held_error(actual, seen, rendered, ~fit)
    selected = code
    info = dict(
        initial=initial,
        final=initial,
        initial_mean=mean,
        final_mean=mean,
        tilt_deg=[0.0, 0.0, 0.0],
        shift_mm=[0.0, 0.0, 0.0],
        fit_accepted=False,
    )
    try:
        points = _points(actual, seen, fit, float(obs["pitch_mm"]))
        trial, tilt = _align(code, original, obs, points, iterations)
        trial, tilt = surface_fit.exterior(code, trial, tilt, obs, actual, seen, fit)
        trial = surface_fit.cuts(trial, tilt, obs, actual, seen, fit, images)
        # A better camera angle alone cannot justify changing the CAD dimensions.
        trial, proposed, prediction, tilt, shift = _candidate(
            code, trial, tilt, obs, actual, seen, fit
        )
        aligned = _world_frame(original, obs, tilt, shift)
        aligned_render = _render(aligned, obs)
        aligned_loss, aligned_mean = _held_error(actual, seen, aligned_render, ~fit)
        info.update(pose_only=aligned_loss, pose_only_mean=aligned_mean)
        if aligned_loss < initial and aligned_mean <= mean:
            centered, rendered = aligned, aligned_render
            info.update(final=aligned_loss, final_mean=aligned_mean, tilt_deg=tilt, shift_mm=shift)
        loss, average = _held_error(actual, seen, prediction, ~fit)
        info.update(trial=loss, trial_mean=average)
        improves = loss < min(initial, aligned_loss)
        if tie_break is not None and loss == min(initial, aligned_loss):
            # Opt-in counterfactual for replaying historical exact ties.
            candidate = _held_windows(actual, seen, prediction, ~fit)
            improves = all(
                tie_break(candidate, _held_windows(actual, seen, reference, ~fit))
                for reference in (unaligned_render, aligned_render)
            )
        if trial != code and improves and average <= min(mean, aligned_mean):
            centered, rendered, selected = proposed, prediction, trial
            info.update(
                final=loss, final_mean=average, tilt_deg=tilt, shift_mm=shift, fit_accepted=True
            )
    except Exception:
        # A failed fit cannot replace the original. Still verify the returned draft.
        info["fit_error"] = True
    try:
        _verify(centered, obs, rendered, actual, seen)
        info.update(accepted=True)
    except Exception:
        info.update(accepted=False)
    return selected, info


def refine(code, obs, iterations=6):
    """Refuse on a native failure or deadline. Never release a partially fitted part."""
    camera.validate_observation(obs)
    require("negative_mask" in obs, "six views required")
    try:
        return bounded(60, _refine, code, obs, iterations)
    except (TimeoutError, RuntimeError) as exc:
        return code, dict(
            accepted=False, fit_accepted=False, fit_error=True, failure=type(exc).__name__
        )
