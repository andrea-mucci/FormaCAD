"""Check individual drawing limits and sampled transverse web spacing on a registered STEP."""

import argparse
from itertools import combinations
import json
import math
import os
from pathlib import Path

import cadquery as cq
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import organic16, precision40 as audit
from .benchmark28 import digest
from .organic16_mesh import check

FEATURE = ("x", "y", "z", "width_x", "width_y")
BOX = tuple(f"{kind}_{axis}" for kind in ("min", "max", "span") for axis in "xyz")


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def limits(row, keys):
    check(type(row) is dict and row and set(row) <= set(keys), "missing or unknown dimension")
    for pair in row.values():
        check(
            type(pair) is list and len(pair) == 2 and all(map(finite, pair)) and pair[0] <= pair[1],
            "expected finite inclusive lower and upper limits in mm",
        )


def errors(row, actual):
    return {key: float(v - np.clip(v, *row[key])) for key in row for v in [actual[key]]}


def match(request, observed):
    check(type(request) is list and len(request) <= 128, "invalid feature group")
    for row in request:
        limits(row, FEATURE)
    if len(request) != len(observed):
        return dict(passed=False, expected=len(request), found=len(observed))
    if not request:
        return dict(passed=True, pairs=[])
    values = [dict(zip(FEATURE, v, strict=True)) for v in observed]
    delta = [[errors(row, v) for v in values] for row in request]
    cost = np.array([[max(map(abs, e.values())) for e in group] for group in delta])
    check(np.isfinite(cost).all(), "nonfinite deviations")
    # Prefer the largest feasible one-to-one assignment, then the smallest excess.
    i, j = linear_sum_assignment((cost > 0) * (len(cost) + 1) + cost / (1 + cost.max()))
    return dict(
        passed=bool((cost[i, j] == 0).all()),
        pairs=[
            dict(request=int(u), observed=int(v), outside_mm=delta[u][v])
            for u, v in zip(i, j, strict=True)
        ],
    )


def spacing(shape, measured, request):
    check(
        type(request) is dict and set(request) == {"minimum_mm", "z_mm"},
        "invalid web specification",
    )
    minimum, zs = request["minimum_mm"], request["z_mm"]
    check(
        finite(minimum)
        and minimum > 0
        and type(zs) is list
        and 1 <= len(zs) <= 64
        and all(map(finite, zs))
        and len(set(zs)) == len(zs),
        "invalid minimum or section elevations",
    )
    bottom, top = [b[2] for b in measured["bounds"]]
    floors = [f[2] for f in measured["floors"]]
    rows = []
    for z in zs:
        check(
            bottom + 1e-5 < z < top - 1e-5 and all(abs(z - h) > 1e-5 for h in floors),
            "choose interior sections away from cap and floor planes",
        )
        wires = cq.Workplane("XY", origin=(0, 0, z)).add(shape).section().wires().vals()
        expected = 1 + measured["genus"] + sum(z > h for h in floors)
        check(
            len(wires) == expected and all(w.IsClosed() for w in wires),
            "unsupported section layout",
        )
        gaps = [float(a.distance(b)) for a, b in combinations(wires, 2)]
        check(all(finite(v) and v >= 0 for v in gaps), "invalid boundary distance")
        rows.append(dict(z_mm=z, loops=len(wires), minimum_mm=min(gaps, default=None)))
    observed = [r["minimum_mm"] for r in rows if r["minimum_mm"] is not None]
    check(observed, "no separate boundaries at requested heights")
    return dict(passed=min(observed) >= minimum, minimum_mm=min(observed), sections=rows)


def evaluate(shape, spec):
    check(
        type(spec) is dict and spec and set(spec) <= {"box", "web", *audit.GROUPS},
        "unknown or empty drawing",
    )
    measured = audit.measure(shape)
    checks = {}
    if "box" in spec:
        limits(spec["box"], BOX)
        values = dict(
            zip(
                BOX,
                [*measured["bounds"][0], *measured["bounds"][1], *measured["spans"]],
                strict=True,
            )
        )
        delta = errors(spec["box"], values)
        checks["box"] = dict(passed=not any(delta.values()), outside_mm=delta)
    for k in audit.GROUPS:
        if k in spec:
            checks[k] = match(spec[k], measured[k])
    if "web" in spec:
        checks["web"] = spacing(shape, measured, spec["web"])
    return dict(
        private=True,
        review_required=True,
        units="mm",
        drawing=spec,
        measured=measured,
        checks=checks,
        passed=all(v["passed"] for v in checks.values()),
    )


def run(step, drawing, output):
    before = [digest(p) for p in (step, drawing)]
    spec = json.loads(drawing.read_text(), object_pairs_hook=organic16.unique)
    report = evaluate(audit.repair29.reopen(step), spec)
    check(before == [digest(p) for p in (step, drawing)], "changed inputs")
    with output.open("x") as f:
        json.dump(
            dict(step=before[0], drawing_hash=before[1], **report), f, allow_nan=False, indent=2
        )
    return report["passed"]


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("step", "drawing", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    raise SystemExit(0 if run(**vars(p.parse_args())) else 2)
