"""Surface sampling, exact triangle depth rendering and rotation-resistant statistics."""

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from formacad.data.mesh_io import check


def rotate(tri, rng):
    return tri @ Rotation.random(random_state=rng).as_matrix().T


def project(tri):
    """Gen-16 camera convention. Enumerate covered pixel centers in bounded vector batches."""
    depth = np.full((3, 64, 64), -np.inf)
    budget = 20_000_000
    for axis, plane in enumerate(depth):
        for start in range(0, len(tri), 256):
            t = np.roll(tri[start : start + 256], -(axis + 1), axis=2)
            t[:, :, :2] = t[:, :, :2] * 31 + 31.5
            lo = np.ceil(t[:, :, :2].min(1)).astype(int).clip(0, 64)
            hi = (np.floor(t[:, :, :2].max(1)).astype(int) + 1).clip(0, 64)
            size = hi - lo
            count = size.prod(1)
            total = int(count.sum())
            budget -= total
            check(budget >= 0, "depth raster work limit")
            if not total:
                continue
            i = np.repeat(np.arange(len(t)), count)
            offset = np.arange(total) - (count.cumsum() - count)[i]
            x = lo[i, 0] + offset % size[i, 0]
            y = lo[i, 1] + offset // size[i, 0]
            a, b, c = t[i].transpose(1, 2, 0)
            bx, by, bz = b - a
            cx, cy, cz = c - a
            dx, dy = x - a[0], y - a[1]
            det = bx * cy - by * cx
            valid = abs(det) >= 1e-14
            divisor = np.where(valid, det, 1.0)
            u, v = (dx * cy - dy * cx) / divisor, (bx * dy - by * dx) / divisor
            inside = valid & (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10)
            z = a[2] + u * bz + v * cz
            np.maximum.at(plane, (y[inside], x[inside]), z[inside])
    mask = np.isfinite(depth)
    check(mask.any(axis=(1, 2)).all(), "empty projected view")
    return np.concatenate([np.where(mask, depth, 0), mask]).astype("f4")


def normalize(tri):
    low, high = tri.min((0, 1)), tri.max((0, 1))
    return (tri - (low + high) / 2) / ((high - low).max() / 2)


def sample(tri, rng, n=2048):
    a, b, c = tri.transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    idx = rng.choice(len(a), n, p=area / area.sum())
    u, v = rng.random((2, n, 1))
    t = np.sqrt(u)
    points = (1 - t) * a[idx] + t * ((1 - v) * b[idx] + v * c[idx])
    return np.c_[points, cross[idx] / area[idx, None]].astype("f4")


def surfaces(images):
    """Back-project visible points and estimate unseen surfaces by carving a depth hull."""
    coords = (np.arange(64) - 31.5) / 31
    hull = np.ones((64, 64, 64), bool)
    points = []
    for axis in range(3):
        mask = images[3 + axis].astype(bool)
        depth = images[axis]
        y, x = np.nonzero(mask)
        points.append(np.roll(np.c_[depth[y, x], coords[x], coords[y]], axis, axis=1))
        # In cyclic order the dimensions are depth, column and row.
        inside = mask.T[None] & (coords[:, None, None] <= depth.T[None] + 0.5 / 31)
        hull &= inside.transpose(np.roll([0, 1, 2], axis))
    visible = np.concatenate(points)
    shell = coords[np.argwhere(hull & ~binary_erosion(hull))]
    return visible, shell if len(shell) >= 32 else visible


def spans(points):
    ext = np.sort(np.ptp(points, axis=0))
    return ext / ext[-1]


def describe(points):
    """Intrinsic statistics independent of file order labels, physical units and object pose."""
    # Use many pairs but bounded neighborhoods. Sampling noise and nearly equal principal
    # moments can change these statistics under rotation.
    rng = np.random.default_rng(181)
    p = points[rng.choice(len(points), 2048, replace=len(points) < 2048)].astype(float)
    p -= p.mean(0)
    radius = np.linalg.norm(p, axis=1)
    scale = np.sqrt(np.mean(radius**2))
    check(scale > 1e-9, "degenerate point distribution")
    p /= scale
    radius /= scale
    eig, basis = np.linalg.eigh(p.T @ p / len(p))
    principal = p @ basis
    a, b = p[rng.integers(len(p), size=(2, 16384))]
    pair = np.linalg.norm(a - b, axis=1)
    neighbors = cKDTree(p).query(p, k=[12, 64])[0]
    q = [0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98]
    return np.concatenate(
        [
            np.sqrt(np.maximum(eig, 0)),
            np.quantile(radius, q),
            np.quantile(pair, q),
            np.quantile(np.abs(principal), q, axis=0).ravel(),
            np.quantile(neighbors, q, axis=0).ravel(),
        ]
    )


def descriptors(cloud, images):
    visible, hull = surfaces(images)
    return (describe(cloud[:, :3]), describe(hull), spans(cloud[:, :3]), spans(visible))
