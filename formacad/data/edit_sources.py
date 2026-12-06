"""Fit editable cross sections with adaptive spacing and conditional circle recovery."""

import argparse
import json
from pathlib import Path

import numpy as np

import formacad.kernel.loft as loft_module
import formacad.kernel.loft_sections as loft_sections_module
from formacad.data.mesh_io import check


def choose(z, features, count):
    """Split the largest remaining linear interpolation residual, preserving endpoints."""
    keep = [0, len(z) - 1]
    values = np.asarray(features).reshape(len(z), -1)
    while len(keep) < count:
        error = np.zeros(len(z))
        for a, b in zip(keep, keep[1:]):
            t = (z[a:b] - z[a]) / (z[b] - z[a])
            diff = values[a:b] - values[a] - t[:, None] * (values[b] - values[a])
            error[a:b] = np.linalg.norm(diff, axis=1)
        i = int(np.argmax(error))
        if error[i] < 1e-6:
            break
        keep.append(i)
        keep.sort()
    return keep


def circle(p):
    """Fit centroid and radius. Reject polygon corners and long chords by testing midpoints."""
    q = np.vstack([p, (p + np.roll(p, 1, axis=0)) / 2])
    x = q - q.mean(0)
    sol, _, rank, _ = np.linalg.lstsq(
        np.column_stack([2 * x, np.ones(len(x))]), (x * x).sum(1), rcond=None
    )
    center = sol[:2] + q.mean(0)
    distances = np.linalg.norm(q - center, axis=1)
    radius = distances.mean()
    if rank != 3 or radius <= 1e-5 or np.max(np.abs(distances - radius)) > 0.0015 * radius:
        return None
    return np.r_[center, radius]


def circular_recipe(base, z, frames, bottom, sections):
    if len(base["openings"]) > 1:
        return None
    circles = [[circle(p) for p in loops] for loops in frames]
    if any(q is None for frame in circles for q in frame):
        return None
    rows = np.array(circles)
    keep = choose(z, rows, min(4 * sections, 65))
    # A least-squares update distributes interpolation bias instead of inscribing both walls.
    knots = z[keep]
    matrix = np.column_stack([np.interp(z, knots, col) for col in np.eye(len(keep))])
    values = np.linalg.lstsq(matrix, rows.reshape(len(z), -1), rcond=None)[0].reshape(
        len(keep), -1, 3
    )
    outer = values[:, 0].tolist()
    levels = knots.tolist()
    if bottom is not None:
        start = circle(bottom)
        if start is None:
            return None
        outer.insert(0, start.tolist())
        levels.insert(0, 0.0)
    r = dict(
        base,
        schema=loft_module.CIRCLES,
        levels=levels,
        outer=outer,
        openings=[values[:, 1].tolist()] if values.shape[1] > 1 else [],
        source=dict(base["source"], sampling="adaptive fitted circles", probes=len(z)),
    )
    try:
        loft_module.validate(r)
    except ValueError:
        return None
    return r


def section_reader(tri, base):
    source = base["source"]
    t = np.asarray(tri)[:, :, source["local_order"]] - source["origin_in_permuted_mm"]
    v, idx = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    lo, hi = v[f, 2].min(1), v[f, 2].max(1)
    z = np.unique(v[:, 2])
    h = base["height_mm"]
    start = base["levels"][base["floor_index"]] * h
    visits = 0

    def read(level):
        nonlocal visits
        span = h - start
        probe = (
            start * 1e-5
            if level == 0 and start
            else np.clip(level * h, start + span * 1e-5, h - span * 1e-5)
        )
        j = np.searchsorted(z, probe)
        if j < len(z) - 1 and z[j] == probe:
            probe += min(0.01 * (z[j + 1] - probe), span * 1e-7)
        active = f[(lo < probe) & (hi > probe)]
        visits += len(active)
        check(visits <= 2_000_000, "adaptive section work limit")
        return loft_sections_module.rings(v, active, probe)

    return read


def compensate(q, p):
    """Move each chord toward the mean signed offset of nearby original edge samples."""
    edge = np.roll(q, -1, axis=0) - q
    length = np.linalg.norm(edge, axis=1)
    check(length.min() > 1e-8, "duplicate polygon nodes")
    normal = np.column_stack([edge[:, 1], -edge[:, 0]]) / length[:, None]
    seg = np.roll(p, -1, axis=0) - p
    distance = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    grid = distance[-1] * (np.arange(512) + 0.5) / 512
    points = np.column_stack([np.interp(grid, distance, np.r_[v, v[0]]) for v in p.T])
    delta = points[:, None] - q
    s = np.clip((delta * edge).sum(2) / length**2, 0, 1)
    nearest = np.linalg.norm(delta - s[:, :, None] * edge, axis=2).argmin(1)
    residual = ((points - q[nearest]) * normal[nearest]).sum(1)
    bias = np.bincount(nearest, residual, minlength=len(q)) / np.maximum(
        1, np.bincount(nearest, minlength=len(q))
    )
    n = np.stack([normal, np.roll(normal, 1, axis=0)], 1)
    b = np.stack([bias, np.roll(bias, 1)], 1)
    shift = (np.linalg.pinv(n, rcond=0.05) @ b[:, :, None])[:, :, 0]
    limit = 0.15 * np.minimum(length, np.roll(length, 1))
    scale = np.minimum(1, limit / np.maximum(1e-12, np.linalg.norm(shift, axis=1)))
    return q + shift * scale[:, None]


def crossings(loops, ys):
    p = np.concatenate(loops)
    d = np.concatenate([np.roll(q, -1, axis=0) - q for q in loops])
    lo, hi = np.sort(np.searchsorted(ys, np.stack([p[:, 1], p[:, 1] + d[:, 1]])), axis=0)
    counts = hi - lo
    check(counts.sum() < 500000, "contour scoring work limit")
    i = np.repeat(np.arange(len(p)), counts)
    y = np.repeat(lo + counts - counts.cumsum(), counts) + np.arange(len(i))
    return y, p[i, 0] + (ys[y] - p[i, 1]) * d[i, 0] / d[i, 1]


def error(loops, approx):
    """Approximate section symmetric difference by parity of both sets of crossings."""
    bounds = np.concatenate([*loops, *approx])[:, 1]
    step = np.ptp(bounds) / 96
    ys = bounds.min() + step * (np.arange(96) + 0.467)
    y, x = crossings([*loops, *approx], ys)
    check(not np.any(np.bincount(y) % 2), "odd section crossing count")
    values = x[np.lexsort((x, y))]
    return float(step * (values[1::2] - values[::2]).sum())


def score(r, z, frames):
    arrays = [np.asarray(r["outer"])[r["floor_index"] :], *[np.asarray(q) for q in r["openings"]]]
    levels = np.asarray(r["levels"])[r["floor_index"] :]
    losses = []
    for level, loops in zip(z, frames, strict=True):
        i = int(np.clip(np.searchsorted(levels, level), 1, len(levels) - 1))
        t = (level - levels[i - 1]) / (levels[i] - levels[i - 1])
        approx = [(1 - t) * q[i - 1] + t * q[i] for q in arrays]
        losses.append(error(loops, approx))
    return float(np.mean(losses))


def polygon(base, levels, frames, sides, adjust):
    families = [[] for _ in range(len(base["openings"]) + 1)]
    for loops in frames:
        for j, p in enumerate(loops):
            q = loft_sections_module.simplify(p, sides)
            if adjust:
                q = compensate(q, p)
            prev = np.array(families[j][-1]) if families[j] else None
            families[j].append(loft_sections_module.align(q, prev).tolist())
    return dict(base, levels=levels, outer=families[0], openings=families[1:])


def fit(tri, axis="z", sections=13, sides=32, circular=True):
    base = loft_module.fit(tri, axis, sections, sides)
    read = section_reader(tri, base)
    start = base["levels"][base["floor_index"]]
    z = np.linspace(start, 1, 129)
    frames = [read(t) for t in z]
    bottom = read(0.0)[0] if start else None
    if circular:
        result = circular_recipe(base, z, frames, bottom, sections)
        if result is not None:
            return result
    # Track signed support distances and areas of each contour, including openings.
    theta = np.arange(32) * np.pi / 16
    directions = np.stack([np.cos(theta), np.sin(theta)])
    signatures = [
        [np.r_[(q @ directions).max(0), np.sqrt(loft_sections_module.area(q))] for q in loops]
        for loops in frames
    ]
    keep = choose(z, signatures, sections)
    adaptive = ([0.0] if start else []) + z[keep].tolist()
    candidates = {"original": base}
    for label, levels in [("cosine", base["levels"]), ("adaptive", adaptive)]:
        loops = [read(t) for t in levels]
        for adjust in (False, True):
            try:
                candidate = polygon(base, levels, loops, sides, adjust)
                loft_module.validate(candidate)
                candidates[label + (" compensated" if adjust else "")] = candidate
            except ValueError:
                continue
    losses = {name: score(r, z, frames) for name, r in candidates.items()}
    rejected = []
    for name in sorted(losses, key=losses.get):
        r = candidates[name]
        try:
            loft_module.body(r)
        except (RuntimeError, ValueError):
            rejected.append(name)
            continue
        r["source"] = dict(
            base["source"],
            sampling=name + " polygons",
            probes=len(z),
            section_error_mm2=losses,
            rejected_builds=rejected,
        )
        return r
    raise ValueError("no valid polygon loft candidate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--axis", choices=list("xyz"), default="z")
    parser.add_argument("--sections", type=int, default=13)
    parser.add_argument("--sides", type=int, default=32)
    parser.add_argument("--polygon-only", action="store_true")
    args = parser.parse_args()
    recipe = fit(
        loft_module.read(args.source), args.axis, args.sections, args.sides, not args.polygon_only
    )
    print(json.dumps(loft_module.export(recipe, args.output, args.native), indent=2))


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"loft": "loft_module", "sec": "loft_sections_module"})
