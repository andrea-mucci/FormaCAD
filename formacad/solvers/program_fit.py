"""Damped image-space least squares over a fixed typed program.

Each trial goes through the same kernel as export. No ground truth, codebook,
shape-specific inverse, or alternative topology enters refinement.
"""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from formacad.data import camera, mesh_io
from formacad.kernel import program


def slots(code):
    for i, (op, *args) in enumerate(code):
        for j, (field, value) in enumerate(zip(program.SPEC[op], args, strict=True), 1):
            if field in ("face", "count") or (field == "depth" and value == 0):
                continue
            yield i, j, field


def images(tri, obs, tilt):
    # Marginalize small camera tilt without changing the program coordinate system.
    centered = tri - obs["center_mm"]
    centered = centered @ Rotation.from_euler("xy", tilt, degrees=True).as_matrix().T
    frame = dict(center_mm=np.zeros(3), extent_mm=[62 * float(obs["pitch_mm"])] * 3)
    front, visible, _ = mesh_io.depth_views(centered, frame)
    back, rear, _ = mesh_io.depth_views(-centered, frame)
    return np.concatenate([front, -back[:, ::-1, ::-1]]), np.concatenate(
        [visible, rear[:, ::-1, ::-1]]
    )


def observed(obs):
    return tuple(
        np.concatenate([obs[p + name] for p in camera.VIEWS]) for name in ("depth_mm", "mask")
    )


def features(depth, mask, pitch):
    # Blur over pixels only. Normalize depth by local support to avoid
    # interpreting lost rays as measured zero. Isolated misses carry little weight.
    support, total = gaussian_filter(
        np.stack((mask, depth / pitch)).astype(float), (0, 0, 1.1, 1.1), truncate=3
    )
    occupancy = np.minimum(support / 0.8, 1)
    level = total / np.maximum(support, 0.12)
    return occupancy, level


def refine(code, obs, iterations=5):
    camera.validate_observation(obs)
    pitch = float(obs["pitch_mm"])
    program.validate(code)
    active = list(slots(code))
    x = np.array([code[i][j] for i, j, _ in active] + [0.0, 0.0], float)
    if len(active) > 128:
        raise ValueError("program exceeds interactive fit budget")
    target, depth = features(*observed(obs), pitch)

    def decode(values):
        rows = [list(row) for row in code]
        for (i, j, _), value in zip(active, values[:-2], strict=True):
            rows[i][j] = float(value)
        return rows

    @lru_cache(maxsize=4)
    def local_mesh(body):
        return program.triangles([list(row) for row in body] + [["move", 0, 0, 0]])

    def residual(values):
        try:
            draft = program.validate(decode(values))
            if any(draft[i][j] == 0 for i, j, name in active if name == "depth"):
                return None
            tri = local_mesh(tuple(map(tuple, draft[:-1]))) + draft[-1][1:]
            seen, level = features(*images(tri, obs, values[-2:]), pitch)
        except Exception:
            # Invalid trial dimensions are outside the feasible kernel domain.
            return None
        diff = (level - depth) * np.minimum(target, seen)
        return np.stack((6 * (seen - target), 4 * np.arcsinh(diff / 4))).ravel()

    error = residual(x)
    if error is None:
        raise ValueError("initial program is not renderable")
    initial = float(error @ error)
    # One finite-difference linearization, followed by rank-one secant updates.
    # This bounds expensive boolean rebuilds even for multi-cut programs.
    step = max(0.35, pitch * 0.75)
    columns = []
    for direction in np.eye(len(x)) * step:
        trial = residual(x + direction)
        if trial is not None:
            columns.append((trial - error) / step)
        else:
            trial = residual(x - direction)
            columns.append((error - trial) / step if trial is not None else np.zeros_like(error))
    jac = np.asarray(columns)
    for _ in range(iterations):
        gram = jac @ jac.T
        damping = np.diag(1 + 0.03 * np.diag(gram))
        delta = np.linalg.solve(gram + damping, -(jac @ error)).clip(-5, 5)
        for scale in (1, 0.5, 0.2):
            candidate = x + scale * delta
            candidate[-2:] = candidate[-2:].clip(-2, 2)
            trial = residual(candidate)
            if trial is not None and trial @ trial < error @ error:
                change = candidate - x
                mismatch = trial - error - change @ jac
                jac += np.outer(change / max(change @ change, 1e-12), mismatch)
                x, error = candidate, trial
                break
        else:
            break
    return decode(x), dict(initial=initial, final=float(error @ error), tilt_deg=x[-2:].tolist())
