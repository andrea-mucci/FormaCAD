"""Capture-only scope and verifier evidence. The target mesh is never an input."""

import numpy as np
from scipy import ndimage

from formacad.data import readable
from formacad.kernel.axial_program import require
from formacad.solvers import gated_search, program_fit, stock_family

CHECKS = ("s1", "s4", "radial", "wall")
VERIFIERS = ("fixed", "scaled", "offset", "scaled_offset")
_ALL = np.ones((3, 3), bool)
_REASONS = {
    "insufficient projection",
    "occluded returns",
    "unexpected silhouette",
    "unexplained opening",
    "insufficient local support",
    "unexplained return",
    "connected relief",
    "coherent surface error",
    "local surface bias",
    "invalid surface residual",
}


def failure():
    return dict(
        checks=dict.fromkeys(CHECKS, 0.0),
        verifiers=dict.fromkeys(VERIFIERS, "unavailable"),
        noise_estimates_mm=[],
        offsets_mm=[],
    )


def _radial(mouth, observed):
    """Mean radial discrepancy in pixels across angular sectors having a drafted rim."""
    if not mouth.any():
        return 0.0
    cy, cx = np.mean(np.argwhere(mouth), axis=0)
    y, x = np.indices(mouth.shape)
    radii = np.hypot(y - cy, x - cx)
    # Adaptive resolution gives each ray bucket several rim pixels even for small holes.
    bins = max(4, min(32, int(np.sqrt(mouth.sum()))))
    sector = (np.arctan2(y - cy, x - cx) * bins / (2 * np.pi)).astype(float)
    sector = np.floor(sector).astype(int) % bins

    def profile(area):
        radius = np.zeros(bins)
        np.maximum.at(radius, sector[area], radii[area])
        return radius

    predicted = profile(mouth)
    return (
        float(np.mean(abs(profile(observed) - predicted)[predicted > 0]))
        if predicted.any()
        else 0.0
    )


def _checks(scene, draft, blank_depth, blank_mask):
    scores = dict.fromkeys(CHECKS, 0.0)
    rendered, masks = draft.image
    disagree = scene.seen & (~masks | (abs(scene.depth - rendered) > 1.5))
    for inner, outer in zip(
        gated_search.footprints(scene, draft, 1),
        gated_search.footprints(scene, draft, 1.25),
        strict=True,
    ):
        _, _, view, mouth = inner
        area = outer[-1]
        boundary = mouth & ~ndimage.binary_erosion(mouth)
        bad = disagree[view] & area
        scores["s1"] = max(scores["s1"], float(bad.sum() / max(1, boundary.sum())))
        scores["s4"] = max(
            scores["s4"], int(ndimage.binary_opening(bad, np.ones((2, 2), bool)).sum())
        )

        # A hole removes material relative to the stock-only render. Require opposing
        # misses for a through ray. The 3x3 majority suppresses isolated dropout.
        sign = 1 if view < 3 else -1
        through = ~scene.seen[view] & ~scene.seen[(view + 3) % 6]
        deeper = scene.seen[view] & (sign * (blank_depth[view] - scene.depth[view]) > 1.5)
        observed = (
            area
            & blank_mask[view]
            & ndimage.median_filter(through | deeper, size=3, mode="constant")
        )
        scores["radial"] = max(scores["radial"], _radial(mouth, observed))

        # A near-grammar pocket can be decoded as a blind hole or slot. Check
        # all drafted mouths, independently of the model's proposed name.
        band = mouth & (ndimage.distance_transform_edt(mouth) <= 2)
        scores["wall"] = max(scores["wall"], float((bad & band).sum() / max(1, band.sum())))
    return scores


def estimates(actual, seen, image, blank, pitch):
    """Per-view depth bias and noise from adjacent residual differences on flat stock."""
    depth, support = image
    blank_depth, blank_support = blank
    offsets, sigmas = [], []
    for a, valid, d, m, stock, bm in zip(
        actual, seen, depth, support, blank_depth, blank_support, strict=True
    ):
        exterior = m & bm & (abs(d - stock) < 0.1)
        flat = (ndimage.maximum_filter(stock, 3) - ndimage.minimum_filter(stock, 3)) <= pitch * 0.6
        region = valid & ndimage.binary_erosion(exterior, structure=_ALL) & flat
        residual = a.astype(float) - d
        delta = np.concatenate(
            [
                (residual[:, 1:] - residual[:, :-1])[(region[:, 1:] & region[:, :-1])],
                (residual[1:] - residual[:-1])[(region[1:] & region[:-1])],
            ]
        )
        if region.sum() < 32 or len(delta) < 16:
            offsets.append(0.0)
            sigmas.append(program_fit.SCREEN_MM)
            continue
        # The cap bounds how much registration or systematic dimension error a
        # single view can absorb. Scale uses differences to reject slow spatial drift.
        offsets.append(float(np.clip(np.median(residual[region]), -0.4, 0.4)))
        mad = np.median(abs(delta - np.median(delta)))
        sigmas.append(float(np.clip(mad / (0.67448975 * np.sqrt(2)), 0.01, 0.8)))
    return offsets, sigmas


def _verifiers(scene, draft, offsets, sigmas, modes):
    pitch = float(scene.obs["pitch_mm"])
    depth, mask = draft.image
    seen = scene.seen
    offset_depth = scene.depth - np.asarray(offsets)[:, None, None]
    fixed = (program_fit.SCREEN_MM,) * 6
    scaled = tuple(max(program_fit.SCREEN_MM, s) for s in sigmas)
    outcomes = {}
    signed = {}
    distance = None
    for mode in modes:
        offset = mode in ("offset", "scaled_offset")
        actual = offset_depth if offset else scene.depth
        sigma = scaled if mode in ("scaled", "scaled_offset") else fixed
        try:
            # Gen-60 tests projections in every view before testing local distances.
            for v in range(6):
                require(mask[v].sum() >= 12, "insufficient projection")
                stock_family._projection(
                    pitch, sigma[v], seen[v], actual[v], seen[(v + 3) % 6], mask[v], depth[v]
                )
            for v in range(6):
                key = (v, offset)
                if key not in signed:
                    if distance is None:
                        distance = program_fit._surface(draft.centered)
                    signed[key] = stock_family._signed_distances(
                        distance, v % 3, pitch, seen[v], actual[v]
                    )
                stock_family._surface_checks(signed[key], pitch, sigma[v], seen[v])
            outcomes[mode] = "pass"
        except ValueError as exc:
            outcomes[mode] = str(exc) if str(exc) in _REASONS else "unavailable"
    return outcomes


def measure(scene, draft, *, modes=VERIFIERS):
    require(set(modes) <= set(VERIFIERS) and len(modes) > 0, "unknown verifier mode")
    stock, groups, pose = readable.split(draft.code)
    blank = scene.render(stock + pose, draft.tilt).image if groups else draft.image
    scores = _checks(scene, draft, *blank) if groups else dict.fromkeys(CHECKS, 0.0)
    offsets, sigmas = estimates(
        scene.depth, scene.seen, draft.image, blank, float(scene.obs["pitch_mm"])
    )
    return dict(
        checks=scores,
        verifiers=_verifiers(scene, draft, offsets, sigmas, modes),
        noise_estimates_mm=sigmas,
        offsets_mm=offsets,
    )


def route(evidence, has_questions, policy):
    if evidence["verifiers"][policy["verifier"]] != "pass":
        return "refuse"
    if has_questions or any(evidence["checks"][k] > t for k, t in policy["thresholds"].items()):
        return "ask"
    return "return"
