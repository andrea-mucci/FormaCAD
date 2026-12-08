"""Registered depth input, fingerprinting and stock measurements without simulator imports."""

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from formacad.data import visible_samples

VIEWS = ("", "negative_")
SHAPES = {
    "center_mm": (3,),
    "pitch_mm": (),
    "points_mm": (512, 3),
    "normals": (512, 3),
    "depth_mm": (3, 64, 64),
    "mask": (3, 64, 64),
}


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
    shape = np.shape(obs["depth_mm"])
    if shape not in ((3, 64, 64), (3, 128, 128)):
        raise ValueError("invalid masked depth")
    for prefix in VIEWS if extra <= obs.keys() else ("",):
        depth, mask = map(np.asarray, (obs[prefix + "depth_mm"], obs[prefix + "mask"]))
        if (
            depth.shape != shape
            or mask.shape != depth.shape
            or mask.dtype.kind != "b"
            or depth.dtype.kind not in "iuf"
            or not np.isfinite(depth).all()
            or not mask.any(axis=(1, 2)).all()
            or np.any(depth[~mask] != 0)
        ):
            raise ValueError("invalid masked depth")


def shared_void(front, rear):
    """Reject isolated pairs of missing rays when estimating the bore footprint."""
    from scipy import ndimage

    return ndimage.binary_opening(~front & ~rear, structure=np.ones((2, 2), bool))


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
    return (np.median(rows[rows.any(axis=1)].argmax(axis=1)) - rows.shape[1] / 2) * pitch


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


def validate_axial(obs):
    """Validate the historical three-view contract with 512 oriented samples."""
    if set(obs) != set(SHAPES) or np.shape(obs["depth_mm"]) != SHAPES["depth_mm"]:
        raise ValueError("invalid axial fields")
    validate_observation(obs)
    for key in ("points_mm", "normals"):
        value = obs[key]
        if (
            value.shape != SHAPES[key]
            or value.dtype.kind not in "iuf"
            or not np.isfinite(value).all()
        ):
            raise ValueError("invalid axial samples")
    if not np.allclose(np.linalg.norm(obs["normals"], axis=1), 1):
        raise ValueError("invalid axial normals")


def _array(data, key):
    # Preflight the shape before NumPy allocates from a potentially forged NPY header.
    stream = BytesIO(data)
    version = np.lib.format.read_magic(stream)
    readers = {
        (1, 0): np.lib.format.read_array_header_1_0,
        (2, 0): np.lib.format.read_array_header_2_0,
    }
    if version not in readers:
        raise ValueError("unsupported camera array format")
    shape, _, dtype = readers[version](stream)
    field = key.removeprefix("negative_")
    permitted = [SHAPES[field]]
    if field in ("depth_mm", "mask"):
        permitted.append((3, 128, 128))
    if (
        shape not in permitted
        or dtype.kind not in "biuf"
        or len(data) - stream.tell() != int(np.prod(shape)) * dtype.itemsize
    ):
        raise ValueError("unexpected camera array")
    stream.seek(0)
    return np.load(stream, allow_pickle=False)


def _read(path, *, allowed, selected):
    limit = 2**20
    with Path(path).open("rb") as stream:
        if stream.seek(0, 2) > 2 * limit:
            raise ValueError("oversized camera archive")
        with ZipFile(stream) as archive:
            entries = archive.infolist()
            names = {entry.filename for entry in entries}
            if (
                len(names) != len(entries)
                or names - {key + ".npy" for key in allowed}
                or sum(entry.file_size for entry in entries) > limit
            ):
                raise ValueError("unexpected observation fields or size")
            return {
                key: _array(archive.read(key + ".npy"), key)
                for key in selected
                if key + ".npy" in names
            }


def read_observation(path, *, allow_high_resolution=False):
    """Keep fixed-grid legacy consumers on 64². Only resolution-aware callers opt in."""
    obs = _read(path, allowed=set(CAMERA_FIELDS) | set(SHAPES), selected=CAMERA_FIELDS)
    validate_observation(obs)
    if not allow_high_resolution and obs["depth_mm"].shape != SHAPES["depth_mm"]:
        raise ValueError("expected legacy camera grid")
    return obs


def read_axial(path, *, rays_only=False):
    """Read three views with samples or derive samples from visible rays."""
    keys = set(SHAPES)
    if rays_only:
        keys -= {"points_mm", "normals"}
    obs = _read(path, allowed=keys, selected=keys)
    if rays_only:
        validate_observation(obs)
        if obs["depth_mm"].shape != SHAPES["depth_mm"]:
            raise ValueError("expected legacy camera grid")
        obs = visible_samples.from_rays(obs, 4404)
    validate_axial(obs)
    return obs


def replace_view(obs, prefix, depth, mask):
    """Replace one axial image within a six-view frame without modifying its source."""
    if (
        prefix not in VIEWS
        or np.shape(depth) != (64, 64)
        or np.shape(mask) != (64, 64)
        or np.asarray(mask).dtype.kind != "b"
        or np.asarray(depth).dtype.kind not in "iuf"
        or "negative_mask" not in obs
    ):
        raise ValueError("invalid repeat")
    validate_observation(obs)
    result = {field: np.array(obs[field], copy=True) for field in CAMERA_FIELDS}
    result[prefix + "depth_mm"][2] = depth
    result[prefix + "mask"][2] = mask
    validate_observation(result)
    return result


def _ranges(triangles, pitch):
    """Both depth extrema in one barycentric pass, in mesh_io axis order."""
    ranges = np.full((2, 3, 128, 128), -np.inf)
    budget = 240_000_000
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        for tri in triangles:
            x, y = tri[0, i] / pitch + 63.5, tri[0, j] / pitch + 63.5
            x1, y1 = tri[1, i] / pitch + 63.5, tri[1, j] / pitch + 63.5
            x2, y2 = tri[2, i] / pitch + 63.5, tri[2, j] / pitch + 63.5
            a, b, d, e = x1 - x, y1 - y, x2 - x, y2 - y
            det = a * e - b * d
            if abs(det) < 1e-14:
                continue
            z = tri[0, axis]
            c, f = tri[1, axis] - z, tri[2, axis] - z
            left = int(np.ceil(max(0.0, min(x, x1, x2))))
            right = int(np.floor(min(127.0, max(x, x1, x2))))
            low = int(np.ceil(max(0.0, min(y, y1, y2))))
            high = int(np.floor(min(127.0, max(y, y1, y2))))
            budget -= max(0, right - left + 1) * max(0, high - low + 1)
            if budget < 0:
                raise ValueError("depth raster work limit")
            for row in range(low, high + 1):
                for col in range(left, right + 1):
                    u = ((col - x) * e - (row - y) * d) / det
                    v = ((row - y) * a - (col - x) * b) / det
                    if u >= -1e-10 and v >= -1e-10 and u + v <= 1 + 1e-10:
                        depth = z + u * c + v * f
                        ranges[0, axis, row, col] = max(ranges[0, axis, row, col], depth)
                        ranges[1, axis, row, col] = max(ranges[1, axis, row, col], -depth)
    return ranges


def render(triangles, obs):
    """Noise-free six-view rendering in a caller-supplied common 128-pixel frame."""
    from numba import njit

    global _raster
    if _raster is None:
        _raster = njit(cache=True)(_ranges)
    center = np.asarray(obs["center_mm"], float)
    pitch = float(obs["pitch_mm"])
    tri = np.ascontiguousarray(triangles, dtype=float) - center
    if (
        tri.ndim != 3
        or tri.shape[1:] != (3, 3)
        or not np.isfinite(tri).all()
        or not 0 < pitch < np.inf
        or np.max(np.abs(tri)) / pitch > 1e10
    ):
        raise ValueError("invalid render frame")
    front, rear = _raster(tri, pitch)
    mask = np.isfinite(front)
    return dict(
        center_mm=center,
        pitch_mm=np.asarray(pitch),
        mask=mask,
        negative_mask=mask.copy(),
        depth_mm=np.where(mask, front, 0).astype("f4"),
        negative_depth_mm=np.where(mask, -rear, 0).astype("f4"),
    )


_raster = None
