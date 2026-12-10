"""Continuous proposals from fit rays only. OCCT and disjoint rays judge the result.

The implicit surfaces below approximate the editable primitives. They provide
cheap derivatives by finite differences even when an intermediate solid would
fail to build. No discrete field is an optimization variable.
"""

import math

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from formacad.kernel import program
from formacad.solvers import tool_rays


def variables(rows):
    for i, row in enumerate(rows):
        for j, field in enumerate(program.SPEC[row[0]], 1):
            if field in ("count", "face") or (field == "depth" and not row[j]):
                continue
            yield i, j, field


def _limits(rows, fields, *, scan_frame=False):
    values = np.array([rows[i][j] for i, j, _ in fields], float)
    lo, hi = values - 4, values + 4
    for k, (i, j, name) in enumerate(fields):
        if name == "angle":
            limit = 17 if scan_frame and rows[i][0] == "yaw" else 15
            lo[k], hi[k] = max(lo[k], -limit), min(hi[k], limit)
        elif name not in ("x", "y", "z", "dx", "dy"):
            lo[k] = max(lo[k], 0.00001)
    return lo, hi


def _apply(rows, fields, values):
    out = [row.copy() for row in rows]
    for (i, j, _), value in zip(fields, values, strict=True):
        out[i][j] = float(value)
    return out


def _local(points, rows, center, tilt):
    yaw = rows[-2][1] if rows[-2][0] == "yaw" else 0
    rotation = Rotation.from_euler("xyz", tilt, degrees=True).as_matrix()
    base = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    return (points @ rotation + center - rows[-1][1:]) @ base


def _stock(points, rows):
    """Approximate signed distance, negative in material, before cuts."""
    x, y, z = points.T
    op = rows[0][0]
    params = dict(zip(program.SPEC[op], rows[0][1:], strict=True))
    half = params["height"] / 2
    radius = params["width"] / 2
    slope = math.tan(math.radians(rows[1][1])) if rows[1][0] == "draft" else 0
    if op == "box":
        side = np.maximum(abs(x) - radius, abs(y) - params["length"] / 2)
    elif op == "polygon":
        count = params["count"]
        angle = math.tau / count
        phase = np.arctan2(y, x) % angle - angle / 2
        side = np.hypot(x, y) * np.cos(phase) - radius * math.cos(angle / 2)
    else:
        side = np.hypot(x, y) - radius
    side = side + slope * (z + half)
    top = side
    if op == "revolve":
        top = side + radius - params["upper_diameter"] / 2
        side_distance = np.maximum(side, np.minimum(top, z + half - params["lower_height"]))
    else:
        side_distance = side
    result = np.maximum(abs(z) - half, side_distance)
    for row in rows:
        if row[0] not in program.EDGES:
            continue
        kind, face, size = row
        upper = face == "top"
        a = top if upper else side
        b = (z if upper else -z) - half
        if kind == "chamfer":
            rim = (a + b + size) / math.sqrt(2)
        else:
            rim = np.hypot(np.maximum(a + size, 0), np.maximum(b + size, 0)) - size
        # A stepped stock can have a lower tier wider than its upper rim.
        if upper and op == "revolve":
            rim = np.minimum(rim, z + half - params["lower_height"])
        result = np.maximum(result, rim)
    return result


def _cloud(depth, mask, pitch):
    axis, row, col = np.nonzero(mask)
    center = (mask.shape[-1] - 1) / 2
    plane = np.column_stack((depth[axis, row, col], (col - center) * pitch, (row - center) * pitch))
    return np.take_along_axis(plane, (np.arange(3) - axis[:, None]) % 3, axis=1)


def exterior(
    original, initial, tilt, obs, depth, seen, fit, *, scan_frame=False, lock_yaw=False, wider=False
):
    fields = [
        key
        for key in variables(original)
        if original[key[0]][0] not in (*program.CUTS, *program.PATTERNS)
        and not (lock_yaw and original[key[0]][0] == "yaw")
    ]
    points = _cloud(depth, seen & fit, float(obs["pitch_mm"]))
    points = points[np.linspace(0, len(points) - 1, min(len(points), 4500), dtype=int)]
    lo, hi = _limits(original, fields, scan_frame=scan_frame)
    if wider:
        # A large starting span error can put even the correct basin outside
        # the historical four-millimetre box. Preserve placement bounds.
        for k, (i, j, name) in enumerate(fields):
            if i == 0:
                lo[k], hi[k] = max(0.01, original[i][j] - 16), original[i][j] + 16
    # A rotation about Z is a nuisance registration parameter only when the
    # grammar has no yaw. Otherwise the two rotations would be confounded.
    z_limit = 0.000001 if scan_frame or original[-2][0] == "yaw" else 2
    lower, upper = np.r_[lo, -2, -2, -z_limit], np.r_[hi, 2, 2, z_limit]
    start = np.clip([*[initial[i][j] for i, j, _ in fields], *tilt, 0], lower, upper)

    def residual(v):
        rows = _apply(original, fields, v[:-3])
        return _stock(_local(points, rows, obs["center_mm"], v[-3:]), rows)

    original_start = np.r_[[original[i][j] for i, j, _ in fields], 0.0, 0.0, 0.0]
    start = min((start, original_start), key=lambda v: np.log1p((residual(v) / 0.55) ** 2).mean())
    result = least_squares(
        residual, start, bounds=(lower, upper), loss="cauchy", f_scale=0.55, max_nfev=18, ftol=1e-5
    ).x
    return _apply(original, fields, result[:-3]), result[-3:].tolist()


_AXES = dict(top=(2, 1), bottom=(2, -1), right=(0, 1), left=(0, -1), front=(1, -1), back=(1, 1))


def _tool(points, rows, limits):
    """Signed distance proxy to the union of all copies of one subtractive operation."""
    row = rows[0]
    axis, sign = _AXES[row[1]]
    x, y = np.delete(points, axis, axis=1).T
    depth = sign * (limits[int(sign > 0), axis] - points[:, axis])
    result = np.full(len(points), np.inf)
    for copy in program._copies(row, rows[1]) if len(rows) > 1 else [row]:
        kind, _, cx, cy, width, *args = copy
        u, v = abs(x - cx), abs(y - cy)
        if kind == "pocket":
            gap = np.maximum(np.maximum(u - width / 2, v - args[0] / 2), depth - args[1])
        elif kind == "slot":
            gap = np.maximum(
                np.hypot(np.maximum(u - (width - args[0]) / 2, 0), v) - args[0] / 2, depth - args[1]
            )
        else:
            radial = np.hypot(u, v)
            gap = radial - width / 2
            if args and args[0]:
                floor = depth - args[0]
                if kind == "point":
                    floor = (floor + radial / math.tan(math.radians(59))) * math.sin(
                        math.radians(59)
                    )
                gap = np.maximum(gap, floor)
            if kind in ("counterbore", "countersink"):
                _, mouth, shoulder = args
                if kind == "counterbore":
                    lip = np.maximum(radial - mouth / 2, depth - shoulder)
                else:
                    slope = (mouth - width) / (2 * shoulder)
                    lip = np.maximum(
                        (radial - mouth / 2 + depth * slope) / math.hypot(1, slope),
                        depth - shoulder,
                    )
                gap = np.minimum(gap, lip)
        result = np.minimum(result, gap)
    return result


def _blocks(rows):
    for i, row in enumerate(rows):
        if row[0] in program.CUTS:
            yield i, rows[i : i + 1 + int(rows[i + 1][0] in program.PATTERNS)]


def _evidence(depth, seen, fit, stock, pitch):
    """Surface hits, recessed hits and certified free space between hit and stock.

    A pair of missing pixels suggests a through opening only with neighbouring
    fit-ray support. Never consult the other checkerboard color, even for dropout.
    """
    outer, mask = stock
    sign = np.array([1, 1, 1, -1, -1, -1])[:, None, None]
    gap = sign * (outer - depth)
    inside = seen & mask & fit & (gap > 1.25)
    absent = ~seen & ~np.roll(seen, 3, axis=0) & fit & mask
    adjacent = ndimage.convolve(absent.astype(np.int16), np.ones((1, 3, 3), int), mode="constant")
    missing = absent & (adjacent >= 3)
    rear = np.roll(outer, 3, axis=0)
    free = inside | missing
    end = np.where(missing, rear, depth)
    samples = [_cloud(outer + (end - outer) * t, free, pitch) for t in (0.06, 0.35, 0.7, 0.96)]
    return (_cloud(depth, seen & fit, pitch), _cloud(depth, inside, pitch), np.vstack(samples))


def cuts(rows, tilt, obs, depth, seen, fit, render, *, only=None, wider=False):
    blocks = list(_blocks(rows))
    if not blocks:
        return rows
    shell = [r for r in rows if r[0] not in (*program.CUTS, *program.PATTERNS)]
    projected = render(program.triangles(shell), obs, tilt)
    blank = [r for r in shell if r[0] not in (*program.EDGES, "yaw", "move")]
    tri = program.triangles([*blank, ["move", 0, 0, 0]])
    limits = np.array([tri.min((0, 1)), tri.max((0, 1))])
    evidence = _evidence(depth, seen, fit, projected, float(obs["pitch_mm"]))
    local = [_local(points, rows, obs["center_mm"], tilt) for points in evidence]
    distances = [np.stack([_tool(points, b, limits) for _, b in blocks]) for points in local]
    result = rows.copy()
    for k, (i, block) in enumerate(blocks):
        if only is not None and i != only:
            continue
        fields = list(variables(block))
        lo, hi = _limits(block, fields)
        if wider:
            for t, (a, b, name) in enumerate(fields):
                if name in ("mouth", "shoulder"):
                    lo[t], hi[t] = max(0.01, block[a][b] - 14), block[a][b] + 14
        points = []
        for cloud, gaps in zip(local, distances, strict=True):
            use = cloud[(gaps[k] < 8) & (gaps[k] <= gaps.min(axis=0) + 0.4)]
            points.append(use[np.linspace(0, len(use) - 1, min(len(use), 1800), dtype=int)])
        solid, wall, empty = map(len, points)
        if not wall and not empty:
            continue
        xyz = np.vstack(points)
        initial = np.array([block[a][b] for a, b, _ in fields], float)

        def residual(v):
            gap = _tool(xyz, _apply(block, fields, v), limits)
            # Surface hits cannot be inside a cutter. Interior hits also
            # locate its wall or floor. Traversed rays must be inside it.
            return np.r_[
                np.minimum(gap[:solid] - 0.12, 0),
                gap[solid : solid + wall] * 0.55,
                np.maximum(gap[solid + wall :] + 0.12, 0),
                (v - initial) * 0.03,
            ]

        v = initial
        for scale in (2.0, 0.35):
            v = least_squares(
                residual, v, bounds=(lo, hi), loss="soft_l1", f_scale=scale, max_nfev=24, ftol=1e-5
            ).x
        axis, sign = _AXES[block[0][1]]
        view = axis + 3 * int(sign < 0)
        outer, mask = projected
        usable = mask & fit & (seen | ~np.roll(seen, 3, axis=0))
        usable[np.arange(6) != view] = False
        front, rear = [
            _local(_cloud(layer, usable, float(obs["pitch_mm"])), rows, obs["center_mm"], tilt)
            for layer in (outer, np.roll(outer, 3, axis=0))
        ]
        measured = np.where(seen, sign * (outer - depth), np.nan)[usable]
        rays = tool_rays.rays(front, rear, measured, axis, sign, limits[int(sign > 0), axis])
        result[i : i + len(block)] = tool_rays.polish(
            rays, block, _apply(block, fields, v), fields, lo, hi
        )
    return result
