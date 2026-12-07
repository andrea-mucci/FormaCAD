"""Paired orthographic captures and depth-only stock measurements in millimetres."""

import numpy as np

from formacad.data.camera import (
    CAMERA_FIELDS as CAMERA_FIELDS,
    camera_digest as camera_digest,
    measure as measure,
    validate_observation as validate_observation,
)
from formacad.data.mesh_io import depth_views
from formacad.data.visible_samples import from_rays
from formacad.data import sensor
from formacad.kernel import axial_program


def from_views(obs, seed):
    """Reconstruct a fixed 512 visible samples. Keep only camera data from the caller."""
    validate_observation(obs)
    positive = from_rays(obs, seed)
    if "negative_mask" not in obs:
        return positive
    depth = np.asarray(obs["negative_depth_mm"], float)
    mask = np.asarray(obs["negative_mask"])
    camera = positive["center_mm"]
    # Central inversion turns all three rear views into ordinary front views.
    rear = from_rays(
        dict(
            center_mm=-camera,
            pitch_mm=positive["pitch_mm"],
            depth_mm=-depth[:, ::-1, ::-1],
            mask=mask[:, ::-1, ::-1],
        ),
        np.random.default_rng([451, seed]),
    )
    return dict(
        positive,
        negative_depth_mm=depth,
        negative_mask=mask,
        points_mm=np.vstack((positive["points_mm"][:256], -rear["points_mm"][:256])),
        normals=np.vstack((positive["normals"][:256], -rear["normals"][:256])),
    )


def capture_triangles(triangles, seed, *, rear_registration_error=False):
    """Render both sides of each axis in a single perturbed registration frame."""
    rng = np.random.default_rng([450, seed])
    rotation, shift = sensor.pose(rng)
    tri = np.asarray(triangles, float) @ rotation.T + shift
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not len(tri) or not np.isfinite(tri).all():
        raise ValueError("expected finite triangles")
    lo, hi = tri.min((0, 1)), tri.max((0, 1))
    camera = 5 * np.round((lo + hi) / 10)
    extent = 5 * np.ceil((np.max(hi - lo) + 8) / 5)
    centered = tri - camera
    frame = dict(center_mm=np.zeros(3), extent_mm=[extent] * 3)
    depth, mask, pitch = depth_views(centered, frame)
    depth, mask = sensor.disturb_rays(depth, mask, rng)
    rear = centered
    if rear_registration_error:
        # A second rigid error around the camera center, unknown to the estimator.
        rotation, shift = sensor.pose(np.random.default_rng([452, seed]))
        rear = centered @ rotation.T + shift
    opposite, valid, _ = depth_views(-rear, frame)
    opposite, valid = sensor.disturb_rays(-opposite[:, ::-1, ::-1], valid[:, ::-1, ::-1], rng)
    front = dict(center_mm=camera, pitch_mm=np.asarray(pitch), depth_mm=depth, mask=mask)
    both = dict(front, negative_depth_mm=opposite, negative_mask=valid)
    return from_views(front, seed), from_views(both, seed)


def capture(program, seed):
    vertices, faces = axial_program.build(program).tessellate(0.01, 0.13)
    return capture_triangles(np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)], seed)
