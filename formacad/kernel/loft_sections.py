"""Trace oriented, closed mesh sections without voxelizing their openings."""

import numpy as np

from formacad.data.mesh_io import check, inspect, BINARY_LIMIT


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def area(p):
    return float(cross(p, np.roll(p, -1, axis=0)).sum() / 2)


def inside(p, q):
    a = p - q
    b = np.roll(a, -1, axis=0)
    active = (a[:, 1] > 0) != (b[:, 1] > 0)
    return bool(np.count_nonzero(active & ((cross(a, b) > 0) == (b[:, 1] > a[:, 1]))) % 2)


def trace(v, f, z, limit=3):
    """Trace all oriented loops between vertex heights, before classifying nesting."""
    pts = v[f]
    above = pts[:, :, 2] > z
    change = np.roll(above, -1, axis=1).astype(int) - above
    row = np.arange(len(f))
    segments = []
    coords = {}
    for col in [change.argmin(1), change.argmax(1)]:
        a = f[row, col]
        b = f[row, (col + 1) % 3]
        ids = np.minimum(a, b) * len(v) + np.maximum(a, b)
        segments.append(ids.tolist())
        p, q = v[a], v[b]
        xy = p[:, :2] + (q[:, :2] - p[:, :2]) * ((z - p[:, 2]) / (q[:, 2] - p[:, 2]))[:, None]
        coords.update(zip(segments[-1], xy))
    edges = dict(zip(*segments))
    check(len(edges) == len(f) and set(edges) == set(edges.values()), "open or branching contour")
    loops = []
    while edges:
        start = key = next(iter(edges))
        points = []
        while key in edges:
            points.append(coords[key])
            key = edges.pop(key)
        check(key == start and len(points) >= 3, "broken contour")
        loops.append(np.asarray(points))
        check(len(loops) <= limit, "too many section loops")
    return loops


def rings(v, f, z):
    loops = trace(v, f, z)
    loops.sort(key=area, reverse=True)
    check(loops and area(loops[0]) > 0, "missing outer section")
    for q in loops[1:]:
        check(area(q) < 0 and inside(loops[0], q[0]), "disconnected section or non-nested opening")
    # Two openings are supported only with stable ordering and a common floor.
    return [loops[0], *[q[::-1] for q in sorted(loops[1:], key=lambda q: q[:, 1].mean())]]


def survey(v, f):
    """A linear triangle mesh can change section connectivity only at vertex heights."""
    z, levels = np.unique(v[:, 2], return_inverse=True)
    check(2 <= len(z) <= 10001, "too many distinct section levels")
    heights = levels[f]
    start, end = heights.min(1), heights.max(1)
    check(int((end - start).sum()) <= 4000000, "section survey work limit")
    add, remove = ([[] for _ in z] for _ in range(2))
    for i, (a, b) in enumerate(zip(start, end)):
        if a != b:
            add[a].append(i)
            remove[b].append(i)
    active = set()
    counts = []
    for i, (lo, hi) in enumerate(zip(z, z[1:])):
        active.difference_update(remove[i])
        active.update(add[i])
        check(active, "empty section")
        counts.append(len(rings(v, f[list(active)], float((lo + hi) / 2))))
    check(
        counts == sorted(counts) and len(set(counts) - {1}) <= 1,
        "opening closes or topology changes along axis",
    )
    return z, counts


def corners(p, n, tolerance=1e-8, minimum=2):
    """Keep up to n high deviation corners."""
    seed = int(np.argmax(p[:, 0]))
    p = np.roll(p, -seed, axis=0)
    keep = [0, int(np.argmax(np.linalg.norm(p - p[0], axis=1)))]
    while len(keep) < min(len(p), n):
        best = (-1, None)
        for a, b in zip(keep, keep[1:] + [len(p)]):
            if b - a < 2:
                continue
            d = p[b % len(p)] - p[a]
            w = p[a + 1 : b] - p[a]
            denom = float(d @ d)
            check(denom > 0, "duplicate section point")
            dist = np.linalg.norm(w - np.clip((w @ d) / denom, 0, 1)[:, None] * d, axis=1)
            i = int(dist.argmax())
            best = max(best, (float(dist[i]), a + i + 1))
        if best[0] <= tolerance and len(keep) >= minimum:
            break
        keep.append(best[1])
        keep.sort()
    return p[keep]


def simplify(p, n):
    """Keep high deviation corners. Split straight spans when more nodes are needed."""
    q = corners(p, n)
    while len(q) < n:
        i = int(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1).argmax())
        q = np.insert(q, i + 1, (q[i] + q[(i + 1) % len(q)]) / 2, axis=0)
    check(area(q) > 0, "collapsed section")
    return q


def align(q, prev):
    if prev is None:
        return q

    def unit(p):
        p = p - p.mean(0)
        return p / np.linalg.norm(p)

    return min(
        (np.roll(q, k, axis=0) for k in range(len(q))),
        key=lambda p: np.linalg.norm(unit(p) - unit(prev)),
    )


def radial(p, c, n):
    a = p - c
    b = np.roll(a, -1, axis=0)
    if np.any(cross(a, b) < -1e-10):
        return None
    angles = np.unwrap(np.arctan2(a[:, 1], a[:, 0]))
    if np.any(np.diff(angles) < -1e-9):
        return None
    theta = np.arange(n) * (2 * np.pi / n)
    q = np.column_stack((np.cos(theta), np.sin(theta)))
    idx = np.searchsorted(angles, (theta - angles[0]) % (2 * np.pi) + angles[0], side="right") - 1
    den = cross(q, b[idx] - a[idx])
    if np.any(abs(den) < 1e-12):
        return None
    radius = cross(a[idx], b[idx]) / den
    return c + q * radius[:, None] if np.min(radius) > 0 else None


def fit(tri, axis="z", sections=9, sides=16):
    check(
        axis in ("x", "y", "z")
        and type(sections) is int
        and 2 <= sections <= 17
        and type(sides) is int
        and 4 <= sides <= 48,
        "unsupported axis or resolution",
    )
    tri = np.ascontiguousarray(tri, dtype=float)
    meta = inspect(tri, limit=BINARY_LIMIT)[0]
    # Positive cyclic permutations preserve winding. Export in this local frame.
    order = {"x": [1, 2, 0], "y": [2, 0, 1], "z": [0, 1, 2]}[axis]
    v, idx = np.unique(tri[:, :, order].reshape(-1, 3), axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    origin = (v.min(0) + v.max(0)) / 2
    origin[2] = v[:, 2].min()
    v -= origin
    euler = len(v) - len(f) // 2
    check(euler in (-2, 0, 2), "unsupported genus")
    z, counts = survey(v, f)
    check(euler == 2 - 2 * (counts[0] - 1), "section topology inconsistent with mesh genus")
    h = float(z[-1])
    floor = float(z[counts.index(counts[-1])]) if counts[-1] > 1 else None
    low, high = v[f, 2].min(1), v[f, 2].max(1)
    bottom = floor or 0.0
    levels = bottom + (h - bottom) * (1 - np.cos(np.linspace(0, np.pi, sections))) / 2
    if bottom > 0:
        levels = np.r_[0.0, levels]
    frames = []
    for level in levels:
        if level == 0 and bottom > 0:
            probe = bottom * 0.001
        else:
            probe = float(np.clip(level, bottom + 0.001 * (h - bottom), h - 0.001 * (h - bottom)))
        if probe in z:
            j = int(np.searchsorted(z, probe))
            probe += min((z[j + 1] - probe) * 0.01, (h - bottom) * 1e-6)
        frames.append(rings(v, f[(low < probe) & (high > probe)], probe))
    samples = []
    for loops in frames:
        center = (loops[0].min(0) + loops[0].max(0)) / 2
        samples.append([radial(q, center, sides) for q in loops])
    use_rays = all(q is not None for frame in samples for q in frame)
    families = [[] for _ in range(counts[-1])]
    for loops, points in zip(frames, samples):
        for j, p in enumerate(loops):
            prev = np.asarray(families[j][-1]) if families[j] else None
            q = points[j] if use_rays else align(simplify(p, sides), prev)
            families[j].append(q.tolist())
    return dict(
        schema="formacad.loft19.v1",
        height_mm=h,
        levels=(levels / h).tolist(),
        outer=families[0],
        openings=families[1:],
        floor_index=int(bottom > 0),
        source=dict(
            axis=axis,
            local_order=order,
            origin_in_permuted_mm=origin.tolist(),
            survey_intervals=len(counts),
            sampling="shared rays" if use_rays else "corner simplification",
            volume_mm3=meta["volume_mm3"],
        ),
    )
