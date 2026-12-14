"""Capture-only scope and verifier evidence. The target mesh is never an input."""

from collections import Counter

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


def failure(*, dropout_aware=False):
    unavailable = dict(
        checks=dict.fromkeys(CHECKS, 0.0),
        verifiers=dict.fromkeys(VERIFIERS, "unavailable"),
        noise_estimates_mm=[],
        offsets_mm=[],
    )
    if dropout_aware:
        unavailable.update(supported_verifiers=unavailable["verifiers"].copy(), missing_evidence=[])
    return unavailable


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


def _opening_evidence(seen, actual, mask, expected, pitch, sigmas, view):
    """Distinguish a missing bore from intersecting patches of lost returns.

    Estimate loss on rays whose opposite hit establishes material. A hole
    missing on both sides cannot inflate that estimate. Opposing patches of
    dropout typically leave one or both sides of their shared rim unobserved.
    """
    opposite = (view + 3) % 6
    core = ndimage.minimum_filter(mask[view], 3, mode="constant")
    missing = core & ~seen[view] & ~seen[opposite]
    labels, _ = ndimage.label(missing)
    sizes = np.bincount(labels.ravel())
    square = ndimage.minimum_filter(missing, 2, mode="constant")
    candidates = set(np.unique(labels[square])) | set(np.flatnonzero(sizes >= 9))
    candidates.discard(0)
    require(candidates, "unexplained opening")

    def rate(a, b):
        population = core & seen[b]
        return float((population & ~seen[a]).sum() / max(1, population.sum()))

    rates = [rate(view, opposite), rate(opposite, view)]
    # Screening score for a 2x2 coincidence across the projection. Contiguous
    # dropout violates independence, so this alone cannot establish a bore.
    coincidence = float(core.sum() * (rates[0] * rates[1]) ** 4)
    counts = Counter()
    for label in sorted(candidates):
        region = labels == label
        rim = core & ~region & ndimage.binary_dilation(region, iterations=2)
        n = int(rim.sum())
        supported = True
        relief = False
        for v, loss in zip((view, opposite), rates, strict=True):
            valid = rim & seen[v]
            margin = pitch + 3 * sigmas[v]
            gap = (1 if v < 3 else -1) * (expected[v] - actual[v])
            # Depth support can be a visible recessed wall, or a sharp void
            # surrounded by observed solid on both sides at the expected depth.
            relief |= stock_family._largest(valid & (gap > margin)) >= 2
            hits = int((valid & (abs(gap) <= margin)).sum())
            expected_hits = n * (1 - loss)
            lower = expected_hits - 3 * np.sqrt(expected_hits * loss)
            supported &= hits >= max(4, n / 2, lower)
        if relief:
            counts["recessed"] += 1
        elif not supported:
            counts["unsupported_rim"] += 1
        elif sizes[label] < 9 and coincidence > 0.001:
            counts["chance"] += 1
        else:
            counts["supported_void"] += 1
    return dict(
        view=view,
        dropout=rates,
        coincidence=coincidence,
        components=dict(counts),
        reject=bool(counts["recessed"] or counts["supported_void"]),
    )


def _verifiers(scene, draft, offsets, sigmas, modes, missing_evidence=None):
    pitch = float(scene.obs["pitch_mm"])
    depth, mask = draft.image
    seen = scene.seen
    offset_depth = scene.depth - np.asarray(offsets)[:, None, None]
    fixed = (program_fit.SCREEN_MM,) * 6
    scaled = tuple(max(program_fit.SCREEN_MM, s) for s in sigmas)
    outcomes = {}
    supported = {}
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
                opposite = seen[(v + 3) % 6]
                try:
                    stock_family._projection(
                        pitch, sigma[v], seen[v], actual[v], opposite, mask[v], depth[v]
                    )
                except ValueError as exc:
                    if missing_evidence is None or str(exc) != "unexplained opening":
                        raise
                    outcomes[mode] = str(exc)
                    if v not in missing_evidence:
                        missing_evidence[v] = _opening_evidence(
                            seen, scene.depth, mask, depth, pitch, sigmas, v
                        )
                    if missing_evidence[v]["reject"]:
                        raise
                    # Resume at the original final projection test.
                    core = ndimage.minimum_filter(mask[v], 3, mode="constant")
                    stock_family._projection_support(seen[v], core)
            for v in range(6):
                key = (v, offset)
                if key not in signed:
                    if distance is None:
                        distance = program_fit._surface(draft.centered)
                    signed[key] = stock_family._signed_distances(
                        distance, v % 3, pitch, seen[v], actual[v]
                    )
                stock_family._surface_checks(signed[key], pitch, sigma[v], seen[v])
            supported[mode] = "pass"
        except ValueError as exc:
            supported[mode] = str(exc) if str(exc) in _REASONS else "unavailable"
        outcomes.setdefault(mode, supported[mode])
    return outcomes, supported


def measure(scene, draft, *, modes=VERIFIERS, dropout_aware=False):
    require(set(modes) <= set(VERIFIERS) and len(modes) > 0, "unknown verifier mode")
    stock, groups, pose = readable.split(draft.code)
    blank = scene.render(stock + pose, draft.tilt).image if groups else draft.image
    scores = _checks(scene, draft, *blank) if groups else dict.fromkeys(CHECKS, 0.0)
    offsets, sigmas = estimates(
        scene.depth, scene.seen, draft.image, blank, float(scene.obs["pitch_mm"])
    )
    evidence = {} if dropout_aware else None
    legacy, supported = _verifiers(scene, draft, offsets, sigmas, modes, evidence)
    result = dict(
        checks=scores,
        verifiers=legacy,
        noise_estimates_mm=sigmas,
        offsets_mm=offsets,
    )
    if dropout_aware:
        result.update(supported_verifiers=supported, missing_evidence=list(evidence.values()))
    return result


def first_failures(inspections, mode, supported):
    """Include passing and unavailable attempts in the first-failure tally."""
    key = "supported_verifiers" if supported else "verifiers"
    return dict(Counter(item[key][mode] for item in inspections))


def support_gate(rows, mode):
    """Pool paired (inspection, typed complete, geometry v3) development outcomes."""
    legacy = dict(verified=0, verified_complete=0, wrong_v3=0)
    supported = legacy.copy()
    diagnosis = Counter()
    attempts = complete = 0
    for screen, typed, geometry in rows:
        attempts += 1
        complete += int(typed)
        for key, counts in (("verifiers", legacy), ("supported_verifiers", supported)):
            if screen[key][mode] == "pass":
                require(geometry in (0, 1), "verified draft missing v3 score")
                counts["verified"] += 1
                counts["verified_complete"] += int(typed)
                counts["wrong_v3"] += int(not geometry)
        if typed and screen["verifiers"][mode] == "unexplained opening":
            diagnosis[screen["supported_verifiers"][mode]] += 1
    gain = supported["verified_complete"] - legacy["verified_complete"]
    enabled = bool(
        complete
        and legacy["verified"]
        and supported["verified"]
        and 20 * gain >= complete
        and supported["wrong_v3"] * legacy["verified"] <= legacy["wrong_v3"] * supported["verified"]
    )
    return dict(
        enabled=enabled,
        attempts=attempts,
        complete=complete,
        legacy=legacy,
        supported=supported,
        complete_gain=gain,
        diagnosis=dict(diagnosis),
    )


def route(evidence, has_questions, policy):
    if evidence["verifiers"][policy["verifier"]] != "pass":
        return "refuse"
    if has_questions or any(evidence["checks"][k] > t for k, t in policy["thresholds"].items()):
        return "ask"
    return "return"
