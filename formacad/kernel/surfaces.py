"""Fit smooth periodic walls without inferring blind depth from tessellation spacing."""

import formacad.data.feedback_examples as feedback_examples_module
import formacad.data.fluted as fluted_module
import formacad.solvers.wall_fit as wall_fit_module
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

import formacad.solvers.fluted_fit as fluted_fit_module
import formacad.solvers.measured_profile as measured_profile_module
from formacad.data.mesh_io import check


def local(uv, t, params):
    """Undo the smooth outer loft in the registered frame."""
    r, aspect, bend, waist, _, twist = params
    levels = np.linspace(0, 1, 9)
    wave = np.sin(np.pi * levels)
    scale = (1 + waist * wave) * np.exp(1j * twist * levels)
    a, b = CubicSpline(levels, np.stack([bend * wave, scale], 1))(t).T
    return ((uv.real + 1j * uv.imag / aspect) / r - a) / b


def distance(uv, t, n, params, floor):
    # The interior loft uses nearly circular sections. Approximate it in the
    # outer frame without assuming a floor plane or a through count.
    delta = abs(local(uv, t, params)[:, None] - fluted_fit_module.centers(n))
    return delta.min(1), delta.argmin(1)


def envelope(x, draft):
    u, t = wall_fit_module.rays(x["mask"], x["depth"], x["center"], x["pitch"], x["h"])
    trials = wall_fit_module.smooth(u, t, [draft])
    _, lobes, start = trials[0]
    basis = measured_profile_module.basis(lobes)

    def residual(v):
        curve = basis[:, 0] + v[4] * basis[:, 1]
        return v[0] * measured_profile_module.radial(curve, local(u, t, v))

    fit = least_squares(
        residual,
        start,
        bounds=(wall_fit_module.LOW, wall_fit_module.HIGH),
        loss="soft_l1",
        f_scale=0.1,
        x_scale="jac",
        max_nfev=60,
    )
    check(fit.success, "smooth envelope fit did not converge")
    error = float(np.mean(abs(fit.fun)))
    uncertain = error > 0.2 or trials[1][0] <= 1.2 * trials[0][0]
    return (
        fit.x,
        lobes,
        dict(
            side_mae_mm=error,
            uncertain=bool(uncertain),
            trials=[dict(lobes=k, mse_mm2=e) for e, k, _ in trials],
        ),
    )


def interior(x, v, opening):
    n = opening["channels"]
    h = x["h"]
    radius = v[0]
    low, high = opening["lo"], opening["hi"]
    mid = (low + high) / 2
    points = x["points"]
    t = points[:, 2] / h
    d, j = distance(points[:, 0] + 1j * points[:, 1], t.clip(0, 1), n, v, None)
    up = x["normals"][:, 2]
    point_floor = (up > 0.999) & (t > 0.04) & (t < 0.42) & (d < high + 0.3 / radius)
    side = (abs(up) < 0.99) & (abs(d - mid) * radius < max(0.8, x["pitch"])) & (t > 0) & (t < 1)
    uv = x["uv"].ravel()
    cap, ids = distance(uv, np.ones(len(uv)), n, v, None)
    inside = (cap <= high) & ~x["cap"].ravel()
    valid = x["mask"][2].ravel()
    empty = inside & ~valid & (cap < low)
    hit = inside & valid
    z = x["depth"][2].ravel()[hit]
    r, which = distance(uv[hit], (z / h).clip(0, 1), n, v, None)
    same = which == ids[hit]
    # A ray terminating well inside the predicted wall is evidence of a flat floor.
    floor = same & (r < low - 0.18 / radius) & (z > 0.04 * h) & (z < 0.42 * h)
    floor_z = np.r_[points[point_floor, 2], z[floor]]
    level = float(np.median(floor_z)) if floor_z.size else None
    wall = same & ~floor & (abs(r - mid) * radius < max(0.8, x["pitch"]))
    if level is not None:
        wall &= abs(z - level) > max(0.35, 4 * x["sigma"])
    # Prefer wall rays, fall back to oriented points or the cap interval.
    values = r[wall] if wall.sum() >= 3 else d[side]
    bore = mid
    if values.size:
        median = np.median(values)
        keep = abs(values - median) <= max(0.01 / radius, 5 * np.median(abs(values - median)))
        bore = float(values[keep].mean())
    bore = float(np.clip(bore, 0.05, 0.6 if n == 1 else 0.25))
    evidence = []
    for i in range(n):
        samples = np.r_[points[point_floor & (j == i), 2], z[floor & (ids[hit] == i)]]
        evidence.append(
            dict(
                open_rays=int((empty & (ids == i)).sum()),
                floor_samples=len(samples),
                floor_z_mm=float(np.median(samples)) if len(samples) else None,
                deep_points=int(
                    (
                        side
                        & (j == i)
                        & (points[:, 2] < (level if level is not None else 0.05 * h) - 0.4)
                    ).sum()
                ),
            )
        )
    return bore, level, evidence, len(values)


def refine(obs, draft):
    fluted_module.mesh(draft)
    x = fluted_fit_module.capture(obs)
    v, lobes, wall = envelope(x, draft)
    screen = fluted_fit_module.openings(x, v, None, distance=distance)
    best = screen[0]
    n = best["channels"]
    bore, level, evidence, count = interior(x, v, best)

    def conflicts(g):
        return sum(
            e["floor_samples"] if i < g else e["open_rays"] + e["deep_points"]
            for i, e in enumerate(evidence)
        )

    ranked = sorted((conflicts(g), g) for g in range(n + 1))
    cost, g = ranked[0]
    issues = []
    if wall["uncertain"]:
        issues.append("Provide a second side profile and confirm the lobe count.")
    if screen[1]["cap_errors"] - best["cap_errors"] <= 2 or best["cap_errors"] > 3:
        issues.append("Confirm the number and positions of the top openings.")
    if cost or ranked[1][0] - cost < 2:
        issues.append("Supply a bottom view or a section to establish channel connectivity.")
    if count < 3:
        issues.append("Measure the upper opening width.")
    for i, e in enumerate(evidence):
        if i < g and not e["open_rays"] and e["deep_points"] < 3:
            issues.append(f"Confirm whether channel {i + 1} is open.")
        if i >= g and (e["floor_samples"] < 3 or abs(e["floor_z_mm"] - level) > 0.25):
            issues.append(f"Measure the floor elevation for channel {i + 1}.")
    fraction = 0.2
    if g < n and level is not None:
        fraction = float(np.clip(level / x["h"], 0.05, 0.4))
        if abs(fraction * x["h"] - level) > 0.01:
            issues.append("Check the floor height against the supported range.")
    recipe = dict(
        schema=fluted_module.SCHEMA,
        **dict(zip(wall_fit_module.KEYS, v.tolist(), strict=True)),
        height_mm=x["h"],
        lobes=lobes,
        channels=n,
        through=g,
        bore_fraction=bore,
        floor_fraction=fraction,
    )
    return recipe, dict(
        **feedback_examples_module.PRIVATE,
        review_required=True,
        questions=issues,
        wall_fit=wall,
        screen=screen,
        evidence=evidence,
        bore_samples=count,
        floor_from_facets=False,
        floor_placeholder=g == n or level is None,
        layout_conflicts=[dict(through=k, conflicts=c) for c, k in ranked],
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"p": "fluted_fit_module", "profile41": "measured_profile_module"}
)
