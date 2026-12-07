"""Paired orthographic captures and depth-only stock measurements in millimetres."""

import hashlib

import numpy as np

from formacad.data.mesh_io import depth_views
from formacad.data.visible_samples import from_rays
from formacad.eval.bench_v1 import sensor
from formacad.kernel import axial_program


CAMERA_FIELDS = ("center_mm", "pitch_mm", "mask", "depth_mm", "negative_mask", "negative_depth_mm")


def camera_digest(obs):
    """Bind the validated camera arrays in historical six-view order."""
    validate_observation(obs)
    digest = hashlib.sha256()
    for key in CAMERA_FIELDS:
        if key in obs:
            value = np.asarray(obs[key])
            digest.update(f"{key}:{value.dtype.str}:{value.shape}:".encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


def validate_observation(obs):
    """Check ray data only. Never trust an accompanying surface sample."""
    required = {"center_mm", "pitch_mm", "mask", "depth_mm"}
    extra = {"negative_mask", "negative_depth_mm"}
    if not required <= obs.keys() or len(extra.intersection(obs)) == 1:
        raise ValueError("expected three or six registered images")
    center, pitch = map(np.asarray, (obs["center_mm"], obs["pitch_mm"]))
    if (
        center.shape != (3,)
        or pitch.shape != ()
        or any(arr.dtype.kind not in "iuf" or not np.isfinite(arr).all() for arr in (center, pitch))
        or pitch <= 0
    ):
        raise ValueError("invalid camera")
    for prefix in ("", "negative_") if extra <= obs.keys() else ("",):
        depth, mask = map(np.asarray, (obs[prefix + "depth_mm"], obs[prefix + "mask"]))
        if (
            depth.shape != (3, 64, 64)
            or mask.shape != depth.shape
            or mask.dtype.kind != "b"
            or depth.dtype.kind not in "iuf"
            or not np.isfinite(depth).all()
            or not mask.any(axis=(1, 2)).all()
            or np.any(depth[~mask] != 0)
        ):
            raise ValueError("invalid masked depth")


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


def _support(depth, mask, sign, axis):
    """Estimate an exterior face or rounded extremum in camera-relative coordinates."""
    hits = sign * depth[mask]
    q25, middle, q75 = np.percentile(hits, [25, 50, 75])
    if axis == 2:
        # A recessed floor may skew the cap median. Drop separate deep returns.
        middle = np.median(hits[hits >= q75 - 1.2])
    elif q75 - q25 > 1.5:
        # A curved side has no large coplanar patch at its extremum.
        middle = np.percentile(hits, 95)
    return sign * middle


def _silhouette(mask, pitch, axis):
    # Look across the requested dimension. Estimate the edge half a pixel
    # outside the first hit in each occupied scanline. The median resists dropout.
    view = (1, 0, 0)[axis]
    rows = mask[view] if axis == (view + 1) % 3 else mask[view].T
    return (np.median(rows[rows.any(axis=1)].argmax(axis=1)) - 32) * pitch


def measure(obs):
    """Return (XYZ spans, XYZ midpoint) for approximately upright axial stock."""
    validate_observation(obs)
    depth = np.asarray(obs["depth_mm"], float)
    mask = np.asarray(obs["mask"])
    high = np.array([_support(depth[i], mask[i], 1, i) for i in range(3)])
    if "negative_mask" in obs:
        back = np.asarray(obs["negative_depth_mm"], float)
        valid = np.asarray(obs["negative_mask"])
        low = np.array([_support(back[i], valid[i], -1, i) for i in range(3)])
    else:
        low = np.array([_silhouette(mask, float(obs["pitch_mm"]), i) for i in range(3)])
    spans = high - low
    center = np.asarray(obs["center_mm"]) + (high + low) / 2
    if not np.isfinite([spans, center]).all() or min(spans) <= 0:
        raise ValueError("inconsistent measured bounds")
    return spans, center
