"""One fixed rigid registration error per scene. No pose oracle is returned to the estimator."""

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.data.mesh_io import depth_views

SETTINGS = dict(
    normal_angle_deg=2.0,
    ray_dropout=0.05,
    translation_mm=0.2,
    rotation_deg=0.5,
    depth_sigma_mm=0.10,
    point_count=512,
)


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def pose(rng):
    axis = unit(rng.standard_normal(3))
    rotation = Rotation.from_rotvec(axis * np.deg2rad(SETTINGS["rotation_deg"])).as_matrix()
    return rotation, unit(rng.standard_normal(3)) * SETTINGS["translation_mm"]


def perturb(normals, rng):
    tangent = unit(np.cross(normals, rng.standard_normal(normals.shape)))
    angle = np.deg2rad(SETTINGS["normal_angle_deg"])
    return normals * np.cos(angle) + tangent * np.sin(angle)


def disturb_rays(depth, mask, rng):
    valid = mask.copy()
    for plane in valid:
        count = round(SETTINGS["ray_dropout"] * int(plane.sum()))
        plane.flat[rng.choice(np.flatnonzero(plane), count, replace=False)] = False
    noisy = np.zeros_like(depth, dtype=float)
    noisy[valid] = depth[valid] + rng.normal(0, SETTINGS["depth_sigma_mm"], valid.sum())
    return noisy, valid


def observe(triangles, seed):
    rng = np.random.Generator(np.random.PCG64([430732, seed]))
    rotation, offset = pose(rng)
    tri = triangles @ rotation.T + offset
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    if not np.isfinite(areas).all() or np.min(areas) <= 0:
        raise ValueError("degenerate triangle")
    idx = rng.choice(len(tri), SETTINGS["point_count"], p=areas / areas.sum())
    weights = rng.dirichlet(np.ones(3), size=len(idx))
    points = (weights[:, :, None] * tri[idx]).sum(1)
    normals = perturb(unit(cross[idx]), rng)
    # Quantized camera framing prevents exact nominal extents leaking through pitch or center.
    lo, hi = tri.min((0, 1)), tri.max((0, 1))
    center = 5 * np.round((lo + hi) / 10)
    extent = 5 * np.ceil((np.max(hi - lo) + 8) / 5)
    depth, mask, pitch = depth_views(tri, dict(center_mm=center, extent_mm=[extent] * 3))
    depth, mask = disturb_rays(depth, mask, rng)
    return dict(
        points_mm=points,
        normals=normals,
        depth_mm=depth,
        mask=mask,
        center_mm=center,
        pitch_mm=np.array(pitch),
    )
