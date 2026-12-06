"""Propose an editable registered fluted recipe and flag missing inspection evidence."""

import formacad.data.feedback_examples as feedback_examples_module
import formacad.data.fluted as fluted_module
import numpy as np

import formacad.models.feedback as feedback_module
import formacad.solvers.wall_fit as wall_fit_module
from formacad.data.mesh_io import check

UNIT = np.exp(2j * np.pi * np.arange(20) / 20)


def capture(obs):
    center = np.asarray(obs["center_mm"], float)
    pitch = np.asarray(obs["pitch_mm"], float)
    points = np.asarray(obs["points_mm"], float)
    normals = np.asarray(obs["normals"], float)
    check(
        center.shape == (3,)
        and np.isfinite(center).all()
        and pitch.shape == ()
        and np.isfinite(pitch)
        and pitch > 0,
        "invalid registration",
    )
    check(
        points.ndim == 2
        and points.shape == normals.shape
        and points.shape[1] == 3
        and len(points) <= 65536
        and np.isfinite(points).all()
        and np.isfinite(normals).all(),
        "invalid oriented samples",
    )
    mask, depth = feedback_module.planes(obs)
    upper = depth[2, mask[2]]
    # Estimate the densest plateau. Reject isolated high outliers.
    ordered = np.sort(upper)
    size = np.searchsorted(ordered, ordered + 0.7) - np.arange(len(upper))
    i = int(np.argmax(size))
    cluster = ordered[i : i + size[i]]
    check(len(cluster) >= 32, "no substantial cap")
    mid = np.median(cluster)
    sigma = 1.4826 * np.median(abs(cluster - mid))
    band = max(0.0001, 4 * sigma)
    h = float(upper[abs(upper - mid) <= band].mean())
    check(1 <= h <= 500, "invalid measured cap")
    y, x = np.indices(mask[2].shape)
    uv = (center[0] + (x - 31.5) * pitch) + 1j * (center[1] + (y - 31.5) * pitch)
    cap = mask[2] & (abs(depth[2] - h) <= band)
    return dict(
        mask=mask,
        depth=depth,
        center=center,
        pitch=float(pitch),
        points=points,
        normals=normals,
        h=h,
        uv=uv,
        cap=cap,
        sigma=float(sigma),
    )


def centers(n):
    return (0.4 if n > 1 else 0) * np.exp(2j * np.pi * np.arange(n) / n)


def fractions(uv, t, n, p, floor):
    """Bore scale that puts each observation on the nearest faceted channel wall."""
    values = []
    heights, rows = np.unique(t, return_inverse=True)
    for c in centers(n):
        center, poly = wall_fit_module.sections(UNIT, c, heights, p, floor, inner=True)
        d = uv - center[rows]
        a, edge = wall_fit_module.edges(d, rows, poly - center[:, None])
        den = wall_fit_module.cross(a, edge)
        values.append(
            np.divide(
                wall_fit_module.cross(d, edge),
                den,
                out=np.full(len(d), np.inf),
                where=abs(den) > 1e-14,
            )
        )
    return np.min(values, axis=0), np.argmin(values, axis=0)


def openings(x, p, floor, distance=fractions):
    """Screen one, two and three equal openings against the observed upper cap."""
    uv = x["uv"]
    interior = abs(uv.real + 1j * uv.imag / p[1]) < 0.76 * p[0]
    check(interior.sum() >= 8, "insufficient cap coverage")
    q = uv[interior]
    missing = ~x["cap"][interior]
    rows = []
    for n in (1, 2, 3):
        v, _ = distance(q, np.ones(len(q)), n, p, floor)
        high = 0.6 if n == 1 else 0.25
        order = np.argsort(v)
        radius = np.r_[0.05, np.clip(v[order], 0.05, high), high]
        k = np.searchsorted(v[order], radius, side="right")
        errors = missing.sum() + k - 2 * np.r_[0, missing[order].cumsum()][k]
        best = radius[errors == errors.min()]
        lo = float(best.min())
        hi = float(np.min(v[v > best.max()], initial=high))
        rows.append(dict(channels=n, cap_errors=int(errors.min()), lo=lo, hi=hi))
    return sorted(rows, key=lambda r: r["cap_errors"])


def inner(x, p, floor, opening):
    n = opening["channels"]
    high = 0.6 if n == 1 else 0.25
    h = x["h"]
    r0 = (opening["lo"] + opening["hi"]) / 2
    points = x["points"]
    t = points[:, 2] / h
    xy = points[:, 0] + 1j * points[:, 1]
    v, j = fractions(xy, t.clip(0, 1), n, p, floor)
    near = abs(v - r0) * p[0] < max(1.0, x["pitch"])
    upright = x["normals"][:, 2] > 0.999
    plateau = upright & (t > 0.04) & (t < 0.42) & (v <= r0 + 0.5 / p[0])
    wall_points = near & (abs(x["normals"][:, 2]) < 0.99) & (t > 0) & (t < 1)
    # Upper rays entering openings either miss, hit side walls, or land on a floor.
    uv = x["uv"].ravel()
    cap_value, cap_id = fractions(uv, np.ones(len(uv)), n, p, floor)
    enters = (cap_value <= opening["hi"]) & ~x["cap"].ravel()
    empty = enters & ~x["mask"][2].ravel()
    hit = enters & x["mask"][2].ravel()
    z = x["depth"][2].ravel()[hit] / h
    r, _ = fractions(uv[hit], z.clip(0, 1), n, p, floor)
    # Exclude near-floor rays before pooling wall measurements.
    off = abs(z - floor) * h > max(0.5, 5 * x["sigma"])
    wall_r = r[off & (abs(r - r0) * p[0] < max(1, x["pitch"]))]
    if len(wall_r) >= 3:
        estimate = np.median(wall_r)
        spread = 1.4826 * np.median(abs(wall_r - estimate))
        use = abs(wall_r - estimate) <= max(1e-5, 4 * spread)
        estimate = wall_r[use].mean()
    elif wall_points.any():
        estimate = np.median(v[wall_points])
    else:
        estimate = r0
    # Bound the solution by the interval supported by the cap, allowing jitter.
    pad = max(1e-6, 0.1 * x["sigma"] / p[0])
    bore = float(np.clip(estimate, max(0.05, opening["lo"] - pad), min(high, opening["hi"] + pad)))
    # Direct floor evidence must lie inside the bore, away from wall intersections.
    flat = (abs(z - floor) * h <= max(0.5, 5 * x["sigma"])) & (r < bore - 0.15 / p[0])
    evidence = []
    for i in range(n):
        level = plateau & (j == i)
        rays = flat & (cap_id[hit] == i)
        deep = wall_points & (j == i) & (t * h < floor * h - 0.4)
        evidence.append(
            dict(
                floor_points=int(level.sum()),
                floor_rays=int(rays.sum()),
                floor_points_z_mm=float(np.median(t[level]) * h) if level.any() else None,
                floor_rays_z_mm=float(np.median(z[rays]) * h) if rays.any() else None,
                open_rays=int((empty & (cap_id == i)).sum()),
                deep_points=int(deep.sum()),
            )
        )
    return bore, evidence, len(wall_r), int(wall_points.sum())


def fuse_floor(recipe, evidence, sigma):
    """Fuse local plateaus with the faceting estimate when depth jitter is measurable."""
    h = recipe["height_mm"]
    start = h * recipe["floor_fraction"]
    total, count = 0.0, 0
    for e in evidence[recipe["through"] :]:
        for source in ("floor_points", "floor_rays"):
            z = e[source + "_z_mm"]
            if z is not None and abs(z - start) <= 0.5:
                total += z * e[source]
                count += e[source]
    if count < 3 or sigma < 0.001:
        return recipe, 0
    # Give the uncertain faceted estimate the weight of three observations.
    fraction = float(np.clip((total + 3 * start) / ((count + 3) * h), 0.05, 0.4))
    return dict(recipe, floor_fraction=fraction), count


def candidate(x, obs, recipe, evidence):
    recipe, fused = fuse_floor(recipe, evidence, x["sigma"])
    rendered = feedback_examples_module.render(recipe, obs)
    mask, depth = feedback_module.planes(rendered)
    both = mask[2] & x["mask"][2]
    delta = np.where(both, abs(depth[2] - x["depth"][2]), 0)
    cost = 2 * int((mask[2] ^ x["mask"][2]).sum()) + float(np.minimum(delta / x["pitch"], 2).sum())
    conflicts = 0
    for i, e in enumerate(evidence):
        if i < recipe["through"]:
            conflicts += e["floor_points"]
        else:
            conflicts += e["deep_points"]
    return dict(
        recipe=recipe,
        fused_floor_samples=fused,
        ray_cost=cost,
        point_conflicts=conflicts,
        score=cost + 2 * conflicts,
    )


def questions(best, second, screen, wall_fit):
    issues = []
    g = best["recipe"]["through"]
    if (
        screen[1]["cap_errors"] - screen[0]["cap_errors"] <= 2
        or best["recipe"]["channels"] != screen[0]["channels"]
    ):
        issues.append("How many openings are on the upper cap?")
    if second["score"] - best["score"] < 2:
        issues.append("Can you supply a bottom view or a section to distinguish competing layouts?")
    for i, e in enumerate(best["evidence"]):
        if i < g:
            if not e["open_rays"] or e["floor_points"]:
                issues.append(f"Does channel {i + 1} open through the base?")
        else:
            count = e["floor_points"] + e["floor_rays"]
            predicted = best["recipe"]["height_mm"] * best["recipe"]["floor_fraction"]
            conflict = any(
                v is not None and abs(v - predicted) > 0.3
                for v in (e["floor_points_z_mm"], e["floor_rays_z_mm"])
            )
            if count < 3 or e["open_rays"] or e["deep_points"] or conflict:
                issues.append(
                    f"Is channel {i + 1} blind, and what is its floor elevation above the base?"
                )
    if best["wall_rays"] < 3:
        issues.append("What is the opening width on the upper cap?")
    if (
        wall_fit["side_mae_mm"] > 0.2
        or wall_fit["lobes"][1]["smooth_mse_mm2"] < 1.2 * wall_fit["lobes"][0]["smooth_mse_mm2"]
    ):
        issues.append("Can you confirm the lobe count and provide another side profile?")
    return issues


def refine(obs, draft, prediction=None):
    """Rank all nine layouts from geometry alone after screening neural envelope starts."""
    starts = [draft] if prediction is None else [draft, prediction]
    for r in starts:
        fluted_module.mesh(r)
    x = capture(obs)
    outer, wall_fit = wall_fit_module.envelope(
        *wall_fit_module.rays(x["mask"], x["depth"], x["center"], x["pitch"], x["h"]), starts
    )
    p = [outer[k] for k in wall_fit_module.KEYS]
    floor = outer["floor_fraction"]
    screen = openings(x, p, floor)
    candidates = []
    for opening in screen:
        n = opening["channels"]
        bore, evidence, nr, npnt = inner(x, p, floor, opening)
        for g in range(n + 1):
            r = dict(
                schema=fluted_module.SCHEMA,
                height_mm=x["h"],
                **outer,
                channels=n,
                through=g,
                bore_fraction=bore,
            )
            candidates.append(
                dict(
                    **candidate(x, obs, r, evidence),
                    evidence=evidence,
                    wall_rays=nr,
                    wall_points=npnt,
                )
            )
    candidates.sort(key=lambda c: c["score"])
    best = candidates[0]
    asks = questions(best, candidates[1], screen, wall_fit)
    return best["recipe"], dict(
        **feedback_examples_module.PRIVATE,
        review_required=True,
        questions=asks,
        candidates=candidates,
        screen=screen,
        wall_fit=wall_fit,
        cap_sigma_mm=x["sigma"],
        facet_floor_fraction=floor,
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"m": "feedback_module", "wall": "wall_fit_module"})
