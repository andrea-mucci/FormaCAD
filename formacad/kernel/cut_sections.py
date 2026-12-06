"""Simulate registered section measurements and fit editable polygonal extrusions."""

import heapq

import numpy as np

import formacad.solvers.region as region_module
import formacad.kernel.sections as sections_module
from formacad.data.mesh_io import BINARY_LIMIT, check, inspect

SCHEMA = "formacad.section33.v1"
MAX_RAW = 65536
BUDGET = 480


def frame(axis):
    return np.roll(np.eye(3), -(axis + 1), axis=0)


def plan(tri, normals, weights, axis, count):
    """Minimize projected surface displacement to the nearest slab boundary.

    Approximate the projected area distribution by three quadrature points per
    triangle. Keep the dominant height in each bin to preserve exact ledges.
    """
    z = tri[:, :, axis]
    lo, hi = float(z.min()), float(z.max())
    h = (z + z.mean(1)[:, None]) / 2
    flat = np.ptp(z, axis=1) == 0
    h[flat] = z[flat]
    w = np.repeat(weights * abs(normals[:, axis]) / 3, 3)
    heights, ids = np.unique(h.ravel(), return_inverse=True)
    mass = np.bincount(ids, weights=w)
    bins = np.rint((heights - lo) * 512 / (hi - lo)).astype(int)
    order = np.argsort(-mass, kind="stable")
    _, idx = np.unique(bins[order], return_index=True)
    representatives = order[idx]
    x = heights[representatives]
    w = np.bincount(bins, weights=mass)[bins[representatives]]
    distances = abs(x[:, None] - x)
    nearest = np.minimum(x - lo, hi - x)
    levels = [lo, hi]
    while len(levels) <= count:
        gain = np.maximum(0, nearest - distances) @ w
        gain[nearest < max(1e-5 * (hi - lo), 2e-6)] = 0
        j = int(np.argmax(gain))
        if gain[j] > 0:
            height = float(x[j])
        else:
            j = int(np.argmax(np.diff(levels)))
            height = (levels[j] + levels[j + 1]) / 2
        levels = sorted([*levels, height])
        nearest = np.minimum(nearest, abs(x - height))
    return float(nearest @ w), axis, levels


def observe(tri, axis=None, count=8):
    """Acquisition simulator. Only this step accesses the complete source mesh."""
    check(type(count) is int and 2 <= count <= 9, "expected two to nine sections")
    if type(axis) is str and axis in ("x", "y", "z"):
        axis = "xyz".index(axis)
    check(axis is None or (type(axis) is int and 0 <= axis <= 2), "invalid axis")
    tri = np.asarray(tri, float)
    _, normals, weights = inspect(tri, limit=BINARY_LIMIT)
    _, axis, levels = min(
        plan(tri, normals, weights, i, count) for i in (range(3) if axis is None else [axis])
    )
    v, ids = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    v = v @ frame(axis).T
    f = ids.reshape(-1, 3)
    z = v[f, 2]
    low, high = z.min(1), z.max(1)
    planes = []
    remaining = MAX_RAW
    for a, b in zip(levels, levels[1:]):
        # Move the probe slightly off exact vertex hits and near-coplanar seams.
        for offset in (0, 0.00001, -0.00001, 0.001, -0.001):
            h = (a + b) / 2 + offset * (b - a)
            if np.min(abs(v[:, 2] - h)) > 1e-9 * (b - a):
                break
        check(not np.any(v[:, 2] == h), "ambiguous section height")
        active = f[(low < h) & (high > h)]
        remaining -= len(active)
        check(len(active) and remaining >= 0, "empty or excessive section")
        loops = sections_module.trace(v, active, h, sections_module.MAX_LOOPS)
        planes.append(dict(height_mm=h, loops_mm=[p.tolist() for p in loops]))
    return dict(schema=SCHEMA, axis=axis, levels_mm=levels, planes=planes)


def number(x):
    return type(x) in (int, float) and -1e6 <= x <= 1e6


def canonical(points, step):
    # Snap shared vertical walls across slabs. Remove redundant samples on
    # straight spans before splitting so triangulation diagonals do not choose
    # different polygon corners on an otherwise identical circular wall.
    p = np.rint(points / step) * step
    p = p[np.any(p != np.roll(p, 1, axis=0), axis=1)]
    check(len(p) >= 3, "collapsed ring")
    prev = np.roll(p, 1, axis=0)
    d = np.roll(p, -1, axis=0) - prev
    t = ((p - prev) * d).sum(1) / np.maximum((d * d).sum(1), step**2)
    deviation = np.linalg.norm(p - prev - np.clip(t, 0, 1)[:, None] * d, axis=1)
    # Avoid simultaneously dropping all points of a densely sampled curve.
    keep = deviation > 1.5 * step
    if keep.sum() >= 3:
        ids = np.flatnonzero(keep)
        gap = (np.roll(ids, -1) - ids) % len(p)
        if gap.max() <= 2:
            p = p[keep]
    return np.roll(p, -np.lexsort((p[:, 1], p[:, 0]))[0], axis=0)


def simplify(rings, step):
    """Spend a shared corner budget on the largest remaining chord errors."""
    keys = [p.tobytes() for p in rings]
    lookup = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    indices = [lookup[k] for k in keys]
    copies = np.bincount(indices)
    rings = list(dict(zip(keys, rings, strict=True)).values())
    heap = []
    keep = []

    def offer(i, a, b):
        p = rings[i]
        if b <= a + 1:
            return
        d = p[b % len(p)] - p[a]
        check(d @ d > 0, "duplicate corner")
        w = p[a + 1 : b] - p[a]
        t = np.clip((w @ d) / (d @ d), 0, 1)
        dist = np.linalg.norm(w - t[:, None] * d, axis=1)
        j = int(dist.argmax())
        if dist[j] > 2 * step:
            heapq.heappush(heap, (-float(dist[j]), i, a, b, a + j + 1))

    for i, p in enumerate(rings):
        b = int(np.argmax(np.linalg.norm(p - p[0], axis=1)))
        keep.append([0, b])
        offer(i, 0, b)
        offer(i, b, len(p))
    # Reserve one more corner for every as-yet two-point loop.
    total = 3 * len(indices)
    while heap:
        _, i, a, b, j = heapq.heappop(heap)
        cost = copies[i] if len(keep[i]) >= 3 else 0
        if len(keep[i]) == 64 or total + cost > BUDGET:
            continue
        keep[i].append(j)
        total += cost
        offer(i, a, j)
        offer(i, j, b)
    check(all(len(k) >= 3 for k in keep), "insufficient corner budget")
    reduced = [p[sorted(k)] for p, k in zip(rings, keep, strict=True)]
    return [reduced[i] for i in indices]


def regions(raw, reduced):
    owners = sections_module.parents(raw)
    check(owners == sections_module.parents(reduced), "changed nesting")
    positive = [sections_module.signed(p) > 0 for p in raw]
    for i, parent in enumerate(owners):
        check(positive[i] == (parent is None or not positive[parent]), "invalid winding")
    return [
        dict(
            outer=p.tolist(),
            holes=[q[::-1].tolist() for j, q in enumerate(reduced) if owners[j] == i],
        )
        for i, p in enumerate(reduced)
        if positive[i]
    ]


def infer(observations):
    """Use registered sections alone. Export via region32.export for solid checks."""
    check(isinstance(observations, dict) and observations.get("schema") == SCHEMA, "invalid schema")
    axis = observations.get("axis")
    check(type(axis) is int and 0 <= axis <= 2, "invalid axis")
    levels, planes = observations.get("levels_mm"), observations.get("planes")
    check(
        type(levels) is list
        and 3 <= len(levels) <= 10
        and all(map(number, levels))
        and min(np.diff(levels)) > 1e-6
        and type(planes) is list
        and len(planes) == len(levels) - 1,
        "invalid section intervals",
    )
    raw = []
    remaining = MAX_RAW
    for i, plane in enumerate(planes):
        check(isinstance(plane, dict), "invalid plane")
        h, loops = plane.get("height_mm"), plane.get("loops_mm")
        check(number(h) and levels[i] < h < levels[i + 1], "misregistered height")
        check(type(loops) is list and 1 <= len(loops) <= sections_module.MAX_LOOPS, "invalid loops")
        group = []
        for p in loops:
            check(
                type(p) is list
                and 3 <= len(p) <= remaining
                and all(type(q) is list and len(q) == 2 and all(map(number, q)) for q in p),
                "invalid section points",
            )
            remaining -= len(p)
            group.append(np.asarray(p, float))
        raw.append(group)
    rings = [p for group in raw for p in group]
    step = max(2e-6, np.ptp(np.concatenate(rings), axis=0).max() * 1e-6)
    reduced = iter(simplify([canonical(p, step) for p in rings], step))
    layers = [regions(group, [next(reduced) for _ in group]) for group in raw]
    recipe = dict(
        schema=region_module.SCHEMA,
        axes=frame(axis).tolist(),
        origin_mm=[0.0] * 3,
        levels_mm=levels.copy(),
        layers=layers,
    )
    region_module.local(recipe)
    return recipe


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"region32": "region_module", "sections23": "sections_module"}
)
