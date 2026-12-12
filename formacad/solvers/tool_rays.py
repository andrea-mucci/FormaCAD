"""Refine a fixed cutter against observed entry rays before the independent OCCT check.

Trace from the uncut shell into the first cut opening. Bisection approximates
the exit on a contiguous cut interval. This local approximation can miss another
opening or a re-entry. Only a full kernel rebuild may replace the input draft.
"""

import math

import numpy as np
from numba import njit

from formacad.kernel import program


@njit(cache=True)
def _inside(kind, x, y, z, width, depth, other, shoulder):
    if depth and z > depth:
        return False
    if kind == 5:
        return abs(x) <= width / 2 and abs(y) <= other / 2
    if kind == 6:
        x = max(abs(x) - (width - other) / 2, 0.0)
        width = other
    elif kind == 4:
        width = min(width, 2 * max(depth - z, 0) * math.tan(math.radians(59.0)))
    elif kind == 2 and z < shoulder:
        width = other
    elif kind == 3 and z < shoulder:
        width = other + (width - other) * z / shoulder
    return 4 * (x * x + y * y) <= width * width


@njit(cache=True)
def _cost(rays, centers, kind, width, depth, other, shoulder):
    total = 0.0
    for ray in rays:
        x, y, z, dx, dy, dz, span, observed = ray
        exit_at = 0.0
        for cx, cy in centers:
            if not _inside(kind, x - cx, y - cy, z, width, depth, other, shoulder):
                continue
            if _inside(kind, x + dx - cx, y + dy - cy, z + dz, width, depth, other, shoulder):
                exit_at = 1.0
                break
            lo, hi = 0.0, 1.0
            for _ in range(16):
                mid = (lo + hi) / 2
                if _inside(
                    kind,
                    x + mid * dx - cx,
                    y + mid * dy - cy,
                    z + mid * dz,
                    width,
                    depth,
                    other,
                    shoulder,
                ):
                    lo = mid
                else:
                    hi = mid
            exit_at = max(exit_at, hi)
        if exit_at == 1 or math.isnan(observed):
            if (exit_at == 1) != math.isnan(observed):
                total += 4.0
        else:
            total += min(4.0, math.log1p(abs(exit_at * span - observed)))
    return total


def rays(front, rear, observed, axis, sign, outer):
    order = [i for i in range(3) if i != axis] + [axis]
    a, b = front[:, order], rear[:, order]
    for points in (a, b):
        points[:, 2] = sign * (outer - points[:, 2])
    delta = b - a
    return np.ascontiguousarray(
        np.column_stack((a, delta, np.linalg.norm(delta, axis=1), observed))
    )


def polish(rays, original, proposal, fields, lo, hi):
    if not len(rays):
        return proposal
    # Match the opcode numbering explicitly. Only translations are repeated.
    kind = ("blind", "through", "counterbore", "countersink", "point", "pocket", "slot").index(
        original[0][0]
    )

    def rows(v):
        block = [r.copy() for r in original]
        for (i, j, _), value in zip(fields, v, strict=True):
            block[i][j] = float(value)
        return block

    start = np.array([original[i][j] for i, j, _ in fields], float)

    def cost(v):
        block = rows(v)
        row = block[0]
        width = row[4]
        if kind >= 5:
            other, depth = row[5:]
            shoulder = 0
            if kind == 6 and width <= other:
                return np.inf
        else:
            depth = row[5] if len(row) > 5 else 0
            other, shoulder = row[6:] if len(row) > 6 else (0, 0)
            if kind in (2, 3) and (other <= width or (depth and shoulder >= depth)):
                return np.inf
        copies = program._copies(*block) if len(block) > 1 else block
        centers = np.array([r[2:4] for r in copies], float)
        return _cost(
            rays, centers, kind, float(width), float(depth), float(other), float(shoulder)
        ) + 0.001 * np.sum((v - start) ** 2)

    initial = np.array([proposal[i][j] for i, j, _ in fields], float)
    names = [name for _, _, name in fields]
    # Restrict work to rays whose entry can be covered somewhere inside
    # the parameter box. An orbit can move sqrt(2)*4 in either direction.
    row = original[0]
    span = max(row[4], row[6] if kind in (2, 3) else row[5] if kind >= 5 else 0)
    copies = list(program._copies(*original)) if len(original) > 1 else original
    use = np.zeros(len(rays), bool)
    for index, copy in enumerate(copies):
        margin = (span + 4) / 2 + 6 + 4 * index * int("dx" in names)
        use |= np.max(abs(rays[:, :2] - copy[2:4]), axis=1) <= margin
    rays = np.ascontiguousarray(rays[use])
    if not len(rays):
        return original

    axes = dict(zip(names, np.eye(len(start)), strict=True))
    directions = list(axes.values())
    for a, b, ratio in (
        ("x", "dx", 1 / max(1, len(copies) - 1)),
        ("y", "dy", 1 / max(1, len(copies) - 1)),
        ("width", "length", 1),
        ("diameter", "mouth", 1),
        ("x", "width", 2),
        ("y", "length", 2),
        ("x", "diameter", 2),
        ("y", "diameter", 2),
        ("mouth", "shoulder", 1),
    ):
        if a in axes and b in axes:
            directions.extend(axes[a] + sign * ratio * axes[b] for sign in (-1, 1))

    def search(v):
        best = cost(v)
        for step in (2.0, 1.0, 0.5, 0.25, 0.125):
            # A conical mouth can trade radius against shoulder depth.
            # Search their joint basin once before sub-pixel refinement.
            if step == 0.5 and "mouth" in axes:
                origin = v.copy()
                for mouth in np.linspace(lo[names.index("mouth")], hi[names.index("mouth")], 17):
                    for shoulder in np.linspace(
                        lo[names.index("shoulder")], hi[names.index("shoulder")], 17
                    ):
                        trial = origin.copy()
                        trial[names.index("mouth")] = mouth
                        trial[names.index("shoulder")] = shoulder
                        value = cost(trial)
                        if value < best:
                            v, best = trial, value
            for _ in range(2):
                previous = best
                for direction in directions:
                    origin = v
                    for sign in (-1, 1):
                        trial = np.clip(origin + sign * step * direction, lo, hi)
                        value = cost(trial)
                        if value < best:
                            v, best = trial, value
                if previous == best:
                    break
        return best, v

    candidates = [search(start)]
    if not np.array_equal(initial, start):
        candidates.append(search(initial))
    return rows(min(candidates, key=lambda pair: pair[0])[1])
