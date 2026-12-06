"""Recover oriented samples from three registered orthographic depth images alone."""

import numpy as np


def slope(depth, mask, axis, pitch):
    # Prefer the shorter one-sided difference at discontinuities. Never wrap a border.
    choices = []
    for step in (-1, 1):
        valid = mask & np.roll(mask, -step, axis)
        border = [slice(None)] * 2
        border[axis] = -1 if step == 1 else 0
        valid[tuple(border)] = False
        delta = (np.roll(depth, -step, axis) - depth) / (step * pitch)
        choices.append(np.where(valid, delta, np.inf))
    a, b = choices
    return np.where(abs(a) < abs(b), a, b)


def from_rays(obs, seed):
    """Use observed hits and their local tangents. Ignore all supplied point and normal arrays."""
    camera = np.asarray(obs["center_mm"], float)
    pitch = float(obs["pitch_mm"])
    depth = np.asarray(obs["depth_mm"], float)
    mask = np.asarray(obs["mask"], bool)
    if (
        camera.shape != (3,)
        or not np.isfinite(camera).all()
        or depth.shape != (3, 64, 64)
        or mask.shape != depth.shape
        or not np.isfinite(depth[mask]).all()
        or not np.isfinite(pitch)
        or pitch <= 0
    ):
        raise ValueError("invalid registered views")
    points = []
    normals = []
    for axis, (plane, valid) in enumerate(zip(depth, mask, strict=True)):
        du = slope(plane, valid, 1, pitch)
        dv = slope(plane, valid, 0, pitch)
        row, col = np.nonzero(valid & np.isfinite(du) & np.isfinite(dv))
        local = np.column_stack([plane[row, col], (col - 31.5) * pitch, (row - 31.5) * pitch])
        direction = np.column_stack([np.ones(len(row)), -du[row, col], -dv[row, col]])
        points.append(camera + np.roll(local, axis, axis=1))
        normals.append(
            np.roll(direction / np.linalg.norm(direction, axis=1, keepdims=True), axis, axis=1)
        )
    cloud = np.concatenate(points)
    if not len(cloud):
        raise ValueError("no usable depth neighbourhood")
    selected = np.random.default_rng(seed).choice(len(cloud), 512, replace=len(cloud) < 512)
    return dict(
        center_mm=camera,
        pitch_mm=np.asarray(pitch),
        depth_mm=depth,
        mask=mask,
        points_mm=cloud[selected],
        normals=np.concatenate(normals)[selected],
    )
