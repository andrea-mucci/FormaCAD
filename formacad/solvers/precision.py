"""Decode-time numeric legality and camera-only continuous refinement.

No cut, pattern, face, or through/blind choice may change here. Intersections
and invalid solids remain possible and must still be checked in the kernel.
"""

from copy import deepcopy
import math

import numpy as np
from scipy.optimize import least_squares

from formacad.data import readable
from formacad.kernel import program
from formacad.solvers import local_search, program_fit, surface_fit, tool_rays


def _face(stock, axis, cut=None):
    """Conservative projected stock envelope before edge treatment.

    A vertical ray may enter a revolved part on either tier. A side ray may
    hit the lower tier only below the step. Use a polygon's incircle on the
    sides and its exact half planes on the ends.
    """
    base = stock[0]
    kind = base[0]
    dims = dict(zip(program.SPEC[kind], base[1:], strict=True))
    radius = dims["width"] / 2
    half = dims["height"] / 2
    apothem = radius
    if kind == "polygon":
        a = (2 * np.arange(base[1]) + 1) * math.pi / base[1]
        normal = np.stack((np.cos(a), np.sin(a)), 1)
        apothem *= math.cos(math.pi / base[1])
    taper = next((math.tan(math.radians(r[1])) for r in stock if r[0] == "draft"), 0.0)
    lengths = [2 * apothem, dims.get("length", 2 * apothem), 2 * half]

    inset = 2 * half * taper if cut and cut[1] == "top" else 0.0
    entry_radius = radius
    if cut and kind == "revolve" and axis == 2:
        # Depth is measured from the outer plane. A through drill may
        # enter on the lower ledge. A blind tool must reach material and
        # a stepped opening must engage the stock before its shoulder.
        depth = cut[6] if cut[0] in ("slot", "pocket") else 0 if cut[0] == "through" else cut[5]
        reach = cut[7] if cut[0] in ("counterbore", "countersink") else depth
        if cut[1] == "top" and reach and reach <= base[2] - base[4] + 0.02:
            entry_radius = base[3] / 2
        if cut[1] == "bottom" and depth and depth >= base[4] - 0.02:
            entry_radius = base[3] / 2

    def inside(x, y):
        if axis == 2:
            if kind == "box":
                return abs(x) < radius - inset - 0.02 and abs(y) < lengths[1] / 2 - inset - 0.02
            if kind == "polygon":
                return np.max(normal @ (x, y)) < apothem - inset - 0.02
            return math.hypot(x, y) < entry_radius - inset - 0.02
        width = lengths[1 - axis] / 2 - taper * (y + half)
        if kind == "revolve" and y >= base[4] - half:
            width = base[3] / 2
        return abs(y) < half - 0.02 and abs(x) < width - 0.02

    return lengths[axis], inside


def _decode(code, *, face_aware):
    """Clamp numeric fields only, including every instance of repeated cuts."""
    if not code:
        return code
    rows = local_search.clamp(code)
    stock, groups, _ = readable.split(rows)
    base = stock[0]
    if base[0] == "revolve":
        # Leave space for edge treatments instead of flattening the upper tier.
        rim = {row[1]: row[2] for row in stock if row[0] in program.EDGES}
        base[4] = max(base[4], rim.get("bottom", 0) + 0.05)
        base[2] = max(base[2], base[4] + rim.get("top", 0) + 0.05)
    for group in groups:
        cut = group[0]
        kind, face = cut[:2]
        span, inside = _face(stock, readable.AXIS[face][0])
        limit = max(0.01, span - 0.05)
        if kind != "through":
            j = 6 if kind in ("pocket", "slot") else 5
            cut[j] = min(cut[j], limit)
        if kind == "point":
            cut[4] = min(cut[4], (cut[5] - 0.005) * 2 * math.tan(math.radians(59)))
        if kind in ("countersink", "counterbore"):
            cut[7] = min(max(0.001, cut[7]), (cut[5] or limit) - 0.005)
        if face_aware:
            _, inside = _face(stock, readable.AXIS[face][0], cut)
        points = [r[2:4] for r in readable.copies(group)]
        if all(inside(*point) for point in points):
            continue
        lo, hi = 0.0, 1.0
        for _ in range(32):
            mid = (lo + hi) / 2
            if all(inside(x * mid, y * mid) for x, y in points):
                lo = mid
            else:
                hi = mid
        cut[2:4] = [v * lo for v in cut[2:4]]
        if len(group) > 1 and group[1][0] == "linear":
            group[1][2:] = [v * lo for v in group[1][2:]]
    return rows


def decode_legacy(code):
    """Initial development clamp, retained only for differential replay."""
    return _decode(code, face_aware=False)


def decode(code):
    """Apply numeric legality in the requested entry face frame."""
    return _decode(code, face_aware=True)


def _turned_start(scene, code):
    """Restart from robust scan Z limits when the network picked the tier height."""
    points = surface_fit._cloud(scene.depth, scene.seen & scene.fit, float(scene.obs["pitch_mm"]))
    low, high = np.quantile(points[:, 2], [0.005, 0.995])
    if high - low <= code[0][4] or abs(high - low - code[0][2]) < 3:
        return None
    trial = deepcopy(code)
    trial[0][2] = float(high - low)
    trial[-1][3] = float((high + low) / 2 + scene.obs["center_mm"][2])
    return trial


def _entry_rays(scene, draft, i):
    """Cut-local entry rays on the fitting checkerboard, including through misses."""
    obs = scene.obs
    code = local_search._inverse(draft.code, obs, draft.tilt)
    stock, _, pose = readable.split(code)
    outer, mask = program_fit.images(program.triangles(stock + pose), obs, draft.tilt)
    blank = [r for r in stock if r[0] not in program.EDGES]
    tri = program.triangles(blank + [["move", 0, 0, 0]])
    axis, sign = readable.AXIS[code[i][1]]
    limit = float((tri.max if sign > 0 else tri.min)((0, 1))[axis])
    view = axis + 3 * int(sign < 0)
    use = scene.fit & mask & (scene.seen | ~np.roll(scene.seen, 3, axis=0))
    use[np.arange(6) != view] = False
    front, rear = [
        surface_fit._local(
            surface_fit._cloud(layer, use, float(obs["pitch_mm"])),
            code,
            obs["center_mm"],
            draft.tilt,
        )
        for layer in (outer, np.roll(outer, 3, axis=0))
    ]
    measured = np.where(scene.seen, sign * (outer - scene.depth), np.nan)[use]
    return tool_rays.rays(front, rear, measured, axis, sign, limit), float(np.ptp(tri[:, :, axis]))


def _cone_start(rays, centers, initial, depth, span):
    """Fit the sloping annulus directly, without fitting the pilot to its slope.

    Points on the pilot wall, floor or blank need not constrain the cone.
    Restrict to plausible annular hits. This is only an extra starting point.
    The ray loss below still includes through misses and unconstrained hits.
    """
    t = rays[:, 7] / np.maximum(rays[:, 6], 1e-8)
    hits = rays[:, :3] + rays[:, 3:6] * t[:, None]
    use = (rays[:, 7] > 0.55) & (hits[:, 2] < (depth or span) - 0.75)
    x, y, d, m, g = initial
    points = hits[use]
    if len(points) < 6:
        return None
    local = points[:, None, :2] - centers[None, :, :]
    nearest = np.argmin(np.sum(local**2, axis=2), axis=1)
    xy = local[np.arange(len(points)), nearest]
    radius = np.linalg.norm(xy, axis=1)
    z = points[:, 2]
    band = (radius >= d / 2 - 0.4) & (
        abs(2 * radius - m + z * math.exp(g)) < max(1.0, 0.2 * (m - d))
    )
    if band.sum() < 6 or np.ptp(z[band]) < 0.6:
        return None

    def residual(v):
        dx, dy, mouth, log_slope = v
        return 2 * np.linalg.norm(xy[band] - (dx, dy), axis=1) - mouth + z[band] * np.exp(log_slope)

    # Keep copy offsets fixed for patterns. Full ray tracing respects their orbit.
    radius_limit = 1.0 if len(centers) == 1 else 1e-8
    box = np.array([radius_limit, radius_limit, 2.0, 2.0])
    start = np.array([0.0, 0.0, m, g])
    fit = least_squares(
        residual,
        start,
        bounds=(start - box, start + box),
        loss="soft_l1",
        f_scale=0.04 + 0.25 * math.exp(g),
        max_nfev=40,
    )
    dx, dy, mouth, log_slope = fit.x
    return np.array([x + dx, y + dy, d, mouth, log_slope])


def _cone(rays, block, span):
    """Search in cone coordinates. Moving the pilot at fixed slope also moves
    the shoulder. Independent diameter/depth steps easily miss this narrow valley.
    """
    row = block[0]
    _, _, x, y, pilot, depth, mouth, shoulder = row
    if not len(rays):
        return row
    centers = np.asarray([r[2:4] for r in readable.copies(block)], float)
    near = np.zeros(len(rays), bool)
    for xy in centers:
        near |= np.linalg.norm(rays[:, :2] - xy, axis=1) < mouth / 2 + 6
    rays = np.ascontiguousarray(rays[near])
    if not len(rays):
        return row
    slope = (mouth - pilot) / shoulder
    initial = np.asarray([x, y, pilot, mouth, math.log(slope)])

    def convert(v):
        a, b, d, m, g = v.tolist()
        return [row[0], row[1], a, b, d, depth, m, (m - d) / math.exp(g)]

    def cost(v):
        trial = convert(v)
        d, m, h = trial[4], trial[6], trial[7]
        if d < 0.01 or h < 0.01 or h >= (depth or span) or max(abs(v[:4] - initial[:4])) > 4:
            return math.inf
        copies = list(readable.copies([trial, *block[1:]]))
        xy = np.asarray([r[2:4] for r in copies], float)
        return tool_rays._cost(rays, xy, 3, d, float(depth), m, h)

    axes = np.eye(5)
    directions = [*axes, axes[2] + axes[3]]
    best = initial
    error = cost(best)
    analytic = _cone_start(rays, centers, initial, depth, span)
    if analytic is not None:
        for delta in np.arange(-1.0, 1.01, 0.0625):
            trial = analytic + delta * axes[2]
            value = cost(trial)
            if value < error:
                best, error = trial, value
    for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625):
        for _ in range(3):
            previous = error
            for direction in directions:
                for sign in (-1, 1):
                    candidate = best + sign * step * direction
                    value = cost(candidate)
                    if value < error:
                        best, error = candidate, value
            if previous == error:
                break
    # In a sampled cone, a range of pilot radii can predict identical rays.
    # Return the middle of the contiguous indistinguishable interval.
    edges = []
    for sign in (-1, 1):
        lo, hi = 0.0, min(1.0, abs(best[3] - best[2]))
        for _ in range(13):
            mid = (lo + hi) / 2
            if cost(best + sign * mid * axes[2]) <= error + 1e-9:
                lo = mid
            else:
                hi = mid
        edges.append(sign * lo)
    return convert(best + np.mean(edges) * axes[2])


def continuous(scene, code):
    """Preserve the historical candidate. Rank every extra trial on fit rays."""
    best, info = local_search.continuous(scene, code)

    def consider(name, draft):
        nonlocal best
        info["trials"].append(dict(name=name, code=draft.code, score=draft.summary()))
        if draft.cost <= best.cost:
            best = draft
            info["chosen"] = name

    if code[0][0] == "revolve":
        try:
            start = _turned_start(scene, code)
            if start is not None:
                candidate, details = local_search.continuous(scene, start)
                consider("span+" + details["chosen"], candidate)
        except Exception as exc:
            info["fit_errors"].append("span: " + local_search.cause(exc))
    for i, block in surface_fit._blocks(best.code):
        if block[0][0] != "countersink":
            continue
        try:
            rays, span = _entry_rays(scene, best, i)
            trial = deepcopy(best.code)
            trial[i] = _cone(rays, block, span)
            if trial[i] != best.code[i]:
                consider("cone", scene.render(trial, best.tilt))
        except Exception as exc:
            info["fit_errors"].append("cone: " + local_search.cause(exc))
    info["fit_error"] = bool(info["fit_errors"])
    return best, info
