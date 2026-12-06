"""Recover a faceted fluted envelope from registered side rays in millimetres."""

import numpy as np
from scipy.optimize import least_squares

from formacad.data.mesh_io import check

KEYS = ("radius_mm", "aspect", "bend", "waist", "flute", "twist")
LOW = [1, 0.6, -0.4, -0.2, 0, -1.2]
HIGH = [500, 1.3, 0.4, 0.2, 0.15, 1.2]


def xy(x, t, p):
    """Map complex cross-section coordinates to XY at normalized heights t."""
    r, a, b, w, _, twist = p
    s = np.sin(np.pi * t)
    z = x * np.exp(1j * twist * t) * (1 + w * s) + b * s
    return r * (z.real + 1j * a * z.imag)


def sections(ring, center, heights, p, floor, inner=False):
    """Intersect each triangulated strip, including its diagonals, with horizontal planes."""
    levels = np.r_[np.linspace(0, floor, 4), np.linspace(floor, 1, 10)[1:]]
    i = np.searchsorted(levels, heights).clip(1, len(levels) - 1)
    t = (heights - levels[i - 1]) / (levels[i] - levels[i - 1])
    t = t[:, None]
    base = xy(center, levels, p)
    layers = xy(center + ring[None], levels[:, None], p)
    a, b = layers[i - 1] * (1 - t), layers[i] * t
    diagonal = a + np.roll(b, -1, 1) if inner else np.roll(a, -1, 1) + b
    # At an exact layer a diagonal duplicates an endpoint, including the angular seam.
    # Split that straight edge at its midpoint to keep angle lookup strictly ordered.
    at_layer = ((t < 1e-10) | (t > 1 - 1e-10)).ravel()
    layer = (a + b)[at_layer]
    diagonal[at_layer] = (layer + np.roll(layer, -1, 1)) / 2
    polygon = np.stack((a + b, diagonal), 2).reshape(len(i), 2 * len(ring))
    return base[i - 1] * (1 - t[:, 0]) + base[i] * t[:, 0], polygon


def edges(delta, rows, vertices):
    """Locate the intersected edge of a star-shaped section about its moving centre."""
    # Sections remain in angular order, with duplicate endpoints at exact layer heights.
    theta = np.angle(vertices)
    start = theta[:, :1]
    relative = (theta - start) % (2 * np.pi)
    # Handle roundoff at the seam and degenerate segments at layer boundaries.
    relative[:, 0] = 0
    angle = (np.angle(delta) - start[rows, 0]) % (2 * np.pi)
    idx = (
        np.searchsorted(
            (relative + 8 * np.arange(len(vertices))[:, None]).ravel(),
            angle + 8 * rows,
            side="right",
        )
        - 1
    )
    i = idx % vertices.shape[1]
    a = vertices[rows, i]
    return a, vertices[rows, (i + 1) % vertices.shape[1]] - a


def cross(a, b):
    return a.real * b.imag - a.imag * b.real


def rays(mask, depth, center, pitch, h):
    pixels, levels = [], []
    for axis in (0, 1):
        row, col = np.nonzero(mask[axis])
        z = ((row if axis == 0 else col) - 31.5) * pitch + center[2]
        v = ((col if axis == 0 else row) - 31.5) * pitch + center[1 - axis]
        d = depth[axis, row, col]
        pixels.append(d + 1j * v if axis == 0 else v + 1j * d)
        levels.append(z / h)
    u, t = np.concatenate(pixels), np.concatenate(levels)
    use = (t >= 0) & (t <= 1)
    check(use.sum() >= 128 and np.ptp(t[use]) > 0.6, "insufficient side coverage")
    return u[use], t[use]


def smooth(u, t, starts):
    """Screen lobe counts and twists using a smooth approximation at sparse rays."""
    idx = np.linspace(0, len(t) - 1, min(512, len(t)), dtype=int)
    wave, z, data = np.sin(np.pi * t[idx]), t[idx], u[idx]

    def residual(p, lobes):
        r, aspect, bend, waist, flute, twist = p
        x = data.real - r * bend * wave
        y = data.imag / aspect
        angle = np.arctan2(y, x) - twist * z
        return np.hypot(x, y) - r * (1 + waist * wave) * (1 + flute * np.cos(lobes * angle))

    # A fitted ellipse supplies a fallback when both neural proposals are poor.
    seed = np.mean([[r[k] for k in KEYS] for r in starts], axis=0)
    ellipse = least_squares(
        residual, [*seed[:4], 0, 0], args=(0,), bounds=(LOW, HIGH), max_nfev=18
    ).x
    output = []
    for lobes in range(3, 11):
        pool = [[r[k] for k in KEYS] for r in starts]
        pool.extend([*ellipse[:4], 0.08, twist] for twist in np.linspace(-1.2, 1.2, 17))
        ranked = sorted(pool, key=lambda x: np.mean(residual(x, lobes) ** 2))
        proposals = pool[: len(starts)] + [ranked[0]]
        proposals.extend([*ellipse[:4], 0.08, t] for t in (-0.95, -0.35, 0.35, 0.95))
        fit = min(
            (
                least_squares(residual, start, args=(lobes,), bounds=(LOW, HIGH), max_nfev=18)
                for start in proposals
            ),
            key=lambda f: f.cost,
        )
        output.append((float(np.mean(fit.fun**2)), lobes, fit.x))
    return sorted(output, key=lambda x: x[0])


def envelope(u, t, starts):
    screen = smooth(u, t, starts)
    _, lobes, seed = screen[0]
    angle = np.arange(48) * (2 * np.pi / 48)
    unit, wave = np.exp(1j * angle), np.cos(lobes * angle)
    heights, rows = np.unique(t, return_inverse=True)

    def residual(x):
        p, floor = x[:6], x[6]
        origin, polygon = sections(unit * (1 + p[4] * wave), 0, heights, p, floor)
        d = u - origin[rows]
        a, edge = edges(d, rows, polygon - origin[:, None])
        return cross(d - a, edge) / np.maximum(abs(edge), 1e-13)

    limits = ([*LOW, 0.05], [*HIGH, 0.4])
    # The renderer's section spacing changes at the floor. Search multiple minima.
    grid = np.unique([*np.linspace(0.05, 0.4, 25), *(r["floor_fraction"] for r in starts)])
    ranked = sorted((np.mean(abs(residual([*seed, f]))), f) for f in grid)
    floors = []
    for _, f in ranked:
        if all(abs(f - prev) > 0.04 for prev in floors):
            floors.append(f)
            if len(floors) == 3:
                break

    def solve(x):
        return least_squares(
            residual, x, bounds=limits, loss="soft_l1", f_scale=0.1, x_scale="jac", max_nfev=40
        )

    best = min((solve([*seed, f]) for f in floors), key=lambda fit: fit.cost)
    # Re-screen the floor after correcting the envelope.
    scores = sorted((np.mean(abs(residual([*best.x[:6], f]))), f) for f in grid)
    alt = solve([*best.x[:6], scores[0][1]])
    best = min((best, alt), key=lambda fit: fit.cost)
    return dict(
        **dict(zip(KEYS, best.x[:6].tolist(), strict=True)),
        lobes=lobes,
        floor_fraction=float(best.x[6]),
    ), dict(
        side_mae_mm=float(np.mean(abs(best.fun))),
        lobes=[dict(lobes=n, smooth_mse_mm2=e) for e, n, _ in screen],
        floor_grid=[dict(fraction=float(f), side_mae_mm=float(e)) for e, f in scores],
    )
