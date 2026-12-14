"""Exhaustive pooled policy selection on development drafts only.

Each threshold axis is enumerated from most permissive to most restrictive.
For each verifier, identical survivor sets can share one policy prefix: every
remaining rule is an intersection. The grid is fixed before scoring. A missing
optional check is off, S1 always has a finite cutoff. The baseline specialist
cutoffs (confidence 0, other 1) still honour mandatory top-other questions.
"""

from collections import Counter
from fractions import Fraction
from math import isfinite, lcm

import numpy as np
from numba import njit

from formacad.eval import opening_evidence
from formacad.inspect import scan_screen
from formacad.kernel.axial_program import require
from formacad.solvers import gated_search, opening_choice


CHECKS = {
    "s1": (2, 1.5, 1, 0.75, 0.6, 0.5, 0.45, 0.42, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0),
    "s4": (None, 32, 24, 16, 12, 8, 4, 0),
    "radial": (None, 6, 4, 3, 2.5, 2, 1.5, 1, 0.75, 0.5),
    "wall": (None, 0.5, 0.4, 0.3, 0.25, 0.2, 0.175, 0.15, 0.125, 0.1, 0.075, 0.05, 0.025, 0),
}
CONFIDENCE = (0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
OTHER = (1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.025)
DEVELOPMENT = ("dev", "dev_extra", "dev_novel", "dev_scope", "dev_new", "dev_mouth", "dev_near")


def _verified(row, mode, supported):
    key = "supported_verifiers" if supported else "verifiers"
    return row["inspection"][key][mode] == "pass"


def route(row, policy):
    """Run the frozen rule using capture-only evidence, without any evaluation fields."""
    if (
        row.get("unsupported")
        or row["other"] > policy["other"]
        or row["confidence"] < policy["confidence"]
    ):
        return "ask"
    if not _verified(row, policy["verifier"], policy["supported"]):
        return "refuse"
    if (
        row["mandatory"]
        or any(name in row["uncertain"] for name in policy["questions"])
        or any(row["inspection"]["checks"][k] > t for k, t in policy["thresholds"].items())
    ):
        return "ask"
    return "return"


def _layout(rows, eligible, panels):
    """Pack disjoint outcome groups into whole words, dropping irrelevant drafts."""
    groups = [[] for _ in range(4 + len(panels))]
    for i, (row, active) in enumerate(zip(rows, eligible, strict=True)):
        if not active:
            continue
        if row["panel"] == "dev":
            group = int(not row["complete"]) + 2 * int(not row["geometry_v3"])
        elif not row["geometry_v3"]:
            group = 4 + panels.index(row["panel"])
        else:
            # A correct scope return affects only the separate question gate.
            continue
        groups[group].append(i)
    bits = [0] * len(rows)
    offsets = [0]
    for group in groups:
        for j, i in enumerate(group):
            bits[i] = 1 << (64 * offsets[-1] + j)
        offsets.append(offsets[-1] + (len(group) + 63) // 64)
    return bits, np.asarray(offsets, dtype=np.int64)


def _words(states, width):
    packed = b"".join(mask.to_bytes(8 * width, "little") for mask in states)
    return np.frombuffer(packed, dtype="<u8").reshape(len(states), width)


@njit(cache=True)
def _cross(checks, questions, offsets, factors, scale, attempts):
    """Reduce the full Cartesian product without storing one row per policy.

    At fixed coverage, order first by feasibility. Only a quality-passing
    fallback minimises the worst rate before comparing typed and v3 counts.
    Keep the unconstrained frontier independently of the constrained winner.
    """
    winners = np.full((attempts + 1, 7), -1, dtype=np.int64)
    frontier = np.full((attempts + 1, 2), -1, dtype=np.int64)
    counts = np.zeros(len(offsets) - 1, dtype=np.int64)
    minimum = scale + 1
    for i in range(len(checks)):
        for j in range(len(questions)):
            for group in range(len(counts)):
                hits = 0
                for word in range(offsets[group], offsets[group + 1]):
                    bits = checks[i, word] & questions[j, word]
                    while bits:
                        bits &= bits - np.uint64(1)
                        hits += 1
                counts[group] = hits
            n = counts[0] + counts[1] + counts[2] + counts[3]
            typed = counts[0] + counts[2]
            v3 = counts[0] + counts[1]
            if (typed, v3) > (frontier[n, 0], frontier[n, 1]):
                frontier[n, 0], frontier[n, 1] = typed, v3
            worst = 0
            for p in range(len(factors)):
                worst = max(worst, counts[4 + p] * factors[p])
            if 4 * n >= attempts:
                minimum = min(minimum, worst)
            quality = n > 0 and 100 * typed >= 87 * n and 100 * v3 >= 98 * n
            tier = 0
            if quality:
                tier = 2 if 50 * worst <= scale else 1
            rank = (tier, -worst if tier == 1 else 0, typed, v3, -worst)
            old = winners[n]
            if rank > (old[0], old[1], old[2], old[3], old[4]):
                winners[n] = (*rank, i, j)
    return winners, frontier, minimum


def _intersections(eligible, dimensions):
    states = {eligible: ()}
    for axis in dimensions:
        updated = {}
        for mask, prefix in states.items():
            for value, passing in axis:
                survivors = mask & passing
                if survivors not in updated:
                    updated[survivors] = (*prefix, value)
        states = updated
    return states


def _question_axis(rows, eligible, bits, field, grid):
    """Test each discretionary question alone before combining allowed rules.

    Withholding a bad verified draft is a gain and withholding a good one a
    loss. Mandatory questions and refusals cannot change the comparison. The
    net gate denominator includes every attempted ordinary and scope draft.
    """
    goods = [int(bool(r["geometry_v3"] and (r["panel"] != "dev" or r["complete"]))) for r in rows]
    axis = [(grid[0], sum(bits))]
    gates = []
    for t in grid[1:]:
        ask = [r[field] < t if field == "confidence" else r[field] > t for r in rows]
        changed = [active and flag for active, flag in zip(eligible, ask, strict=True)]
        after = [good ^ change for good, change in zip(goods, changed, strict=True)]
        gate = opening_evidence.edit_gate(goods, after)
        gates.append(dict(threshold=t, **gate))
        if gate["passed"]:
            axis.append((t, sum(bit for bit, flag in zip(bits, ask, strict=True) if not flag)))
    return axis, gates


def _rank(attempts, n, complete, v3, worst, scale):
    """Compare rates by integer cross products, including both boundary equalities."""
    quality = n and 100 * complete >= 87 * n and 100 * v3 >= 98 * n
    if quality and 50 * worst <= scale:
        return (4, n, complete, v3, -worst), "target"
    if quality and 4 * n >= attempts:
        return (3, -worst, n, complete, v3), "fallback"
    # Keep a visibly infeasible diagnostic if neither prescribed set is nonempty.
    if quality:
        return (2, -worst, n, complete, v3), "below_minimum"
    if 4 * n >= attempts:
        return (1, Fraction(complete, n), Fraction(v3, n), -worst, n), "insufficient_quality"
    return (0, n, complete, v3, -worst), "infeasible"


def _frontier(points):
    """Unconstrained nondominated coverage and typed-complete pairs."""
    best = {}
    for point in points:
        n = point["returned"]
        if n and (n not in best or (point["complete"], point["v3"]) > best[n][:2]):
            best[n] = point["complete"], point["v3"], point
    result = []
    for n in sorted(best, reverse=True):
        complete, _, point = best[n]
        if not result or complete * result[-1]["returned"] > result[-1]["complete"] * n:
            result.append(point)
    return result


def _validate(rows, supported):
    require(set(supported) == set(scan_screen.VERIFIERS), "missing verifier gates")
    for row in rows:
        require(
            row["panel"] in DEVELOPMENT,
            "only pooled development drafts may calibrate a policy",
        )
        scores = row["inspection"]["checks"]
        require(
            set(scores) == set(CHECKS)
            and all(isfinite(x) and x >= 0 for x in scores.values())
            and 0 <= row["confidence"] <= 1
            and 0 <= row["other"] <= 1
            and (row["panel"] != "dev" or row["complete"] in (0, 1))
            and set(row["uncertain"]) <= set(opening_choice.QUESTIONS),
            "invalid capture evidence",
        )
        if any(_verified(row, mode, active) for mode, active in supported.items()):
            require(row["geometry_v3"] in (0, 1), "verified draft without geometry score")


def search(rows, supported):
    """Search one fitted edit option across every seed in a family."""
    rows = list(rows)
    _validate(rows, supported)
    sizes = Counter(r["panel"] for r in rows)
    attempts = sizes.pop("dev", 0)
    require(attempts and sizes, "both ordinary and scope development are required")
    scale = lcm(*sizes.values())
    factors = np.asarray([scale // size for size in sizes.values()], dtype=np.int64)
    gates = {}
    points = []
    best = ()
    minimum = scale + 1
    for mode in scan_screen.VERIFIERS:
        active = supported[mode]
        eligible = [_verified(r, mode, active) and not r["mandatory"] for r in rows]
        bits, offsets = _layout(rows, eligible, list(sizes))
        confidence, low_gates = _question_axis(rows, eligible, bits, "confidence", CONFIDENCE)
        other, other_gates = _question_axis(rows, eligible, bits, "other", OTHER)
        gates[mode] = dict(confidence=low_gates, other=other_gates)
        evidence = [(r, bit) for r, bit in zip(rows, bits, strict=True) if bit]
        axes = []
        for field, grid in CHECKS.items():
            scores = [(r["inspection"]["checks"][field], bit) for r, bit in evidence]
            axes.append([(t, sum(b for v, b in scores if t is None or v <= t)) for t in grid])
        subsets = [
            (names, sum(b for r, b in evidence if not set(names).intersection(r["uncertain"])))
            for names in gated_search.subsets(opening_choice.QUESTIONS)
        ]
        checks = _intersections(sum(bits), axes)
        questions = _intersections(sum(bits), [subsets, confidence, other])
        winners, frontier, low = _cross(
            _words(checks, offsets[-1]),
            _words(questions, offsets[-1]),
            offsets,
            factors,
            scale,
            attempts,
        )
        minimum = min(minimum, low)
        check_values = list(checks.values())
        question_values = list(questions.values())
        for n, profile in enumerate(winners.tolist()):
            if profile[0] < 0:
                continue
            points.append(
                dict(
                    attempts=attempts,
                    returned=n,
                    complete=int(frontier[n, 0]),
                    v3=int(frontier[n, 1]),
                )
            )
            _, _, complete, v3, negative, i, j = profile
            rank, tier = _rank(attempts, n, complete, v3, -negative, scale)
            if rank <= best:
                continue
            best = rank
            names, low, high = question_values[j]
            policy = dict(
                verifier=mode,
                supported=active,
                thresholds={
                    k: t for k, t in zip(CHECKS, check_values[i], strict=True) if t is not None
                },
                questions=list(names),
                confidence=low,
                other=high,
            )
            result = dict(
                attempts=attempts,
                returned=n,
                complete=complete,
                v3=v3,
                tier=tier,
                worst=-negative / scale,
            )
    # Recount wrong returns using the same single-row route used in confirmation.
    scope = {p: dict(attempts=size, wrong=0) for p, size in sizes.items()}
    for row in rows:
        if row["panel"] in sizes and not row["geometry_v3"] and route(row, policy) == "return":
            scope[row["panel"]]["wrong"] += 1
    require(
        result["worst"] == max(r["wrong"] / r["attempts"] for r in scope.values()),
        "scope routing differs from selection",
    )
    result["scope"] = scope
    result["minimum_worst_25"] = None if minimum > scale else minimum / scale
    return dict(policy=policy, result=result, frontier=_frontier(points), gates=gates)


def merge(results):
    """Select across fitted edit options using the same ordered objective."""
    results = list(results)
    require(results, "no development candidates")
    sample = results[0]["result"]
    sizes = {p: v["attempts"] for p, v in sample["scope"].items()}
    scale = lcm(*sizes.values())

    def rank(candidate):
        stats = candidate["result"]
        require(
            stats["attempts"] == sample["attempts"]
            and {p: v["attempts"] for p, v in stats["scope"].items()} == sizes,
            "different development panels",
        )
        worst = max(v["wrong"] * (scale // sizes[p]) for p, v in stats["scope"].items())
        return _rank(
            stats["attempts"], stats["returned"], stats["complete"], stats["v3"], worst, scale
        )[0]

    winner = max(results, key=rank)
    minimum = [r["result"]["minimum_worst_25"] for r in results]
    best = min((v for v in minimum if v is not None), default=None)
    return dict(
        winner,
        result=dict(winner["result"], minimum_worst_25=best),
        frontier=_frontier(p for r in results for p in r["frontier"]),
    )
