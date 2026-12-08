"""Fixed Gen-57 scoring and arm choice. The evaluator must isolate native calls."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from formacad.data import camera, readable
from formacad.eval import programs as study
from formacad.kernel import program
from formacad.kernel.axial_program import require

BINS = ("0", "1", "2", "3-4")
FILTERS = ("axial", "round", "single")
SCOPES = ["+".join(s) for n in range(1, 4) for s in combinations(FILTERS, n)]
SEEDS = (5701, 5702, 5703)


def bucket(count):
    require(0 <= count <= 4, "unexpected source cut count")
    return BINS[min(count, 3)]


def scopes(code):
    """Filter whole programs. 'single' excludes repeats but permits independent cuts."""
    cuts = [r for r in code if r[0] in program.CUTS]
    if not cuts:
        return []
    flags = {
        "axial": all(r[1] in ("top", "bottom") for r in cuts),
        "round": all(r[0] not in ("slot", "pocket") for r in cuts),
        "single": all(r[0] not in program.PATTERNS for r in code),
    }
    return [s for s in SCOPES if all(flags[k] for k in s.split("+"))]


def reference(tri):
    """Fix the physical frame from truth alone. No registration or rescaling of the draft."""
    low, high = tri.min((0, 1)), tri.max((0, 1))
    frame = dict(center_mm=(low + high) / 2, pitch_mm=np.asarray((max(high - low) + 8) / 126))
    return readable.render(tri, frame)


def _windows(values):
    # All stride-one 3x3 sums. Float64 avoids rounding near the inclusive boundary.
    values = np.asarray(values, dtype=float)
    rows = values[:, :-2] + values[:, 1:-1] + values[:, 2:]
    return rows[:, :, :-2] + rows[:, :, 1:-1] + rows[:, :, 2:]


def geometry_right(target, candidate):
    """Exact support in each block. Mean absolute depth error over its hits <= 1 mm."""
    for k in ("center_mm", "pitch_mm"):
        require(np.array_equal(target[k], candidate[k]), "different scoring frames")
    for prefix in camera.VIEWS:
        mask = target[prefix + "mask"]
        require(mask.shape == (3, 128, 128), "expected native six-view scoring")
        if not np.array_equal(mask, candidate[prefix + "mask"]):
            return False
        key = prefix + "depth_mm"
        error = abs(np.asarray(target[key], float) - candidate[key])
        if not np.isfinite(error).all() or np.any(_windows(error * mask) > _windows(mask)):
            return False
    return True


def empty():
    return dict(executable=0, exact=0, geometry=0, complete=0)


def grade(truth, code, target_tri=None, *, target_view=None):
    """Call inside a deadline. Untyped controls have geometry only (exclude exact denominator)."""
    result = empty()
    if code is None:
        return result
    try:
        shape = program.build(code)
        result["executable"] = 1
    except Exception as exc:
        return dict(result, failure=type(exc).__name__)
    if truth is not None:
        try:
            diff = study.errors(readable.canonical(truth), readable.canonical(code))
            result["exact"] = int(diff is not None)
            if study.close(diff):
                with TemporaryDirectory() as tmp:
                    program.reopen(shape, Path(tmp) / "check.step")
                result["complete"] = 1
        except Exception as exc:
            result["typed_failure"] = type(exc).__name__
    try:
        if target_view is None:
            target_view = reference(program.triangles(truth) if target_tri is None else target_tri)
        tri = program.tessellate(shape)
        # Reject any geometry outside the scoring cube instead of silently cropping it.
        if np.max(abs(tri - target_view["center_mm"])) <= 64 * float(target_view["pitch_mm"]):
            result["geometry"] = int(geometry_right(target_view, readable.render(tri, target_view)))
    except Exception as exc:
        result["geometry_failure"] = type(exc).__name__
    return result


def wilson(errors, n):
    if not n:
        return None
    require(0 <= errors <= n, "invalid rate")
    z = 1.959963984540054
    p = errors / n
    center = p + z**2 / (2 * n)
    delta = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return [max(0, (center - delta) / (1 + z**2 / n)), min(1, (center + delta) / (1 + z**2 / n))]


def summarize(rows):
    totals = defaultdict(Counter)
    cameras = set()
    for row in rows:
        require(row["camera"] not in cameras, "duplicate observation")
        cameras.add(row["camera"])
        panel = row["panel"]
        groups = [panel]
        if row["group"]:
            groups.append(panel + "/" + row["group"])
        if panel == "dev":
            groups.extend("scope/" + s for s in row["scopes"])
        n = row["cuts"]
        typed = int(row["typed"])
        values = Counter(n=1, typed=typed, cuts=int(n > 0) * typed, failures=int("failure" in row))
        for arm, score in row["scores"].items():
            for field in empty():
                values[arm + "_" + field] = score[field]
            values[arm + "_cuts_exact"] = int(n > 0) * score["exact"]
        if "f" in row["scores"]:
            accepted = int(row["fit"]["accepted"])
            before, after = row["scores"]["e"], row["scores"]["f"]
            values.update(
                returned=accepted,
                right=accepted * after["geometry"],
                wrong=accepted * (1 - after["geometry"]),
                returned_exact=accepted * after["exact"],
                recovered=int(n > 0 and before["exact"] and after["complete"]),
                fit_failures=int("failure" in row["fit"]),
                lost=int(before["complete"] > after["complete"]),
                gained=int(before["complete"] < after["complete"]),
            )
        for group in groups:
            totals[group].update(values)
            totals[group + "/" + bucket(n)].update(values)
    return {k: dict(v) for k, v in totals.items()}


def rate(stats, group, metric="e_exact"):
    row = stats[group]
    return Fraction(row[metric], row["n"])


def multi(stats):
    rows = [stats["dev/" + k] for k in BINS[2:]]
    return Fraction(sum(row["e_exact"] for row in rows), sum(row["n"] for row in rows))


def select(arms):
    """A and B refer to 96k runs. C6 and C12 are paired inference variants when present."""
    require(set(arms) in ({"A", "B"}, {"A", "B", "C6", "C12"}), "incomplete comparison")
    for stats in arms.values():
        for panel in ("train", "dev"):
            require(
                stats[panel]["n"] == sum(stats[panel + "/" + k]["n"] for k in BINS) == 1000,
                "missing comparisons",
            )
    gap = rate(arms["A"], "train") - rate(arms["A"], "dev")
    count = 192000 if gap > Fraction(15, 100) else 96000
    best = max(map(multi, arms.values()))
    close = [
        k
        for k in ("A", "B", "C6", "C12")
        if k in arms and best - multi(arms[k]) <= Fraction(3, 100)
    ]
    winner = max(close, key=lambda k: rate(arms[k], "dev/1"))
    stats = arms[winner]
    probe = rate(stats, "dev/1") < Fraction(1, 2)
    eligible = (
        [
            s
            for s in SCOPES
            if "scope/" + s + "/1" in stats and rate(stats, "scope/" + s + "/1") >= Fraction(7, 10)
        ]
        if probe
        else []
    )
    # Breadth is empirical one-cut support. Break ties in favor of fewer restrictions.
    proposed = max(
        eligible, key=lambda s: (stats["scope/" + s + "/1"]["n"], -s.count("+")), default=None
    )
    return dict(count=count, winner=winner, probe=probe, proposed=proposed)


def gates(stats, held, audit):
    fresh = stats["test"]
    require(fresh["n"] == sum(stats["test/" + k]["n"] for k in BINS) == 2000, "missing fresh cases")
    require(stats["train"]["n"] == stats["dev"]["n"] == 1000, "missing memorization comparison")
    require(
        len(held) == 5 and all(stats["held/" + g]["n"] == 64 for g in held), "missing held cases"
    )
    require(
        len(audit) == 11 and all(stats["audit10/" + g]["n"] == 24 for g in audit),
        "missing audit cases",
    )
    return dict(
        T1=[
            rate(stats, "test/" + k) >= Fraction(t, 100)
            for k, t in zip(BINS, (90, 70, 45, 20), strict=True)
        ],
        T2=all("e_geometry" in r and "e_exact" in r for r in stats.values()),
        T3=abs(rate(stats, "train") - rate(stats, "test")) <= Fraction(15, 100),
        T4_complete=bool(
            fresh["e_cuts_exact"] and 10 * fresh["recovered"] >= 6 * fresh["e_cuts_exact"]
        ),
        T5=[rate(stats, "held/" + g) >= Fraction(4, 10) for g in held],
        T6=bool(fresh["returned"] and 10 * fresh["right"] >= 9 * fresh["returned"]),
        T7=sum(stats["audit10/" + g]["e_exact"] >= 12 for g in audit) >= 6,
    )
