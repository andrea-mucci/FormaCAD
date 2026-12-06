"""Recover a reviewable plate graph from unordered circular wall measurements."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import recover36 as rec, tools34, unified_geometry as geo
from .placement import dimensions, STOCK

Review = rec.Review
SCHEMA = "formacad.circular_measurements41.v1"
FIELDS = ("x", "y", "diameter", "low", "high")


def require(condition, reason):
    if not condition:
        raise Review(reason)


def walls(request, edit):
    """Absolute Z limits and centers for a generated or reconstructed state."""
    p = geo.expand_parameters(request, edit)
    t = p["thickness"]
    out = []
    for kind, x, y, s in geo._instances(request, p):
        require(kind in ("boss", "hole", "pocket", *geo.CHILDREN), "unsupported feature")
        top = t + s.get("height", 0)
        low = t if kind == "boss" else top - s["recess"] if "recess" in s else 0
        out.append(
            dict(outside=kind == "boss", x=x, y=y, diameter=s["diameter"], low=low, high=top)
        )
    return out


def validate(state):
    require(
        type(state) is dict and set(state) == {"parameters", "walls"}, "expected drivers and walls"
    )
    dimensions(state["parameters"])
    p = state["parameters"]
    require(STOCK <= p.keys() and min(p[k] for k in STOCK) > 0, "missing positive stock dimensions")
    rows = state["walls"]
    require(type(rows) is list and 1 <= len(rows) <= 32, "expected one to 32 walls")
    for w in rows:
        require(
            type(w) is dict and set(w) == set(FIELDS) | {"outside"} and type(w["outside"]) is bool,
            "invalid circular wall",
        )
        dimensions({k: w[k] for k in FIELDS})
        require(w["diameter"] > 0 and w["high"] > w["low"], "degenerate circular wall")


def align(base, current, travel):
    """Accept only one feasible bijection under the declared center displacement bound."""
    require(len(base) == len(current), "missing or extra wall")
    allowed = np.array(
        [
            [
                a["outside"] == b["outside"]
                and math.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= travel
                for b in current
            ]
            for a in base
        ]
    )
    i, j = linear_sum_assignment(~allowed)
    require(allowed[i, j].all(), "no consistent correspondence within travel bound")
    for a, b in zip(i, j, strict=True):
        allowed[a, b] = False
        require(
            not allowed[linear_sum_assignment(~allowed)].all(),
            "ambiguous correspondence, use smaller probes or identify the features",
        )
        allowed[a, b] = True
    return [current[k] for k in j]


def snap(x, y, tol):
    """Unique affine law on a sixteenth grid, given bounded independent measurement errors."""
    a = np.column_stack((np.ones(len(x)), x - x[0]))
    require(
        np.linalg.matrix_rank(a) == a.shape[1] and np.linalg.cond(a) < 1e5,
        "vary drivers independently",
    )
    inv = np.linalg.pinv(a)
    slopes = inv[1:] @ y
    radius = tol * np.abs(inv[1:]).sum(1)[:, None] + 1e-9

    def unique(v, error):
        lo = np.ceil((v - error) * 16)
        hi = np.floor((v + error) * 16)
        require((lo == hi).all(), "no unique sixteenth-grid fit within tolerance")
        return lo / 16

    w = unique(slopes, radius)
    offsets = y - x @ w
    lo, hi = offsets.max(0) - tol - 1e-9, offsets.min(0) + tol + 1e-9
    require((lo <= hi).all(), "inconsistent affine observations")
    b = unique((lo + hi) / 2, (hi - lo) / 2)
    fitted = x @ w + b
    require(np.max(np.abs(fitted - y)) <= tol + 1e-9, "fit failed replay")
    return fitted


def groups(rows, p):
    """Build root features and resolve child attachment in the stock frame."""
    t = round(p["thickness"], 10)
    roots = {}
    for i, w in enumerate(rows):
        if w["outside"]:
            require(w["low"] == t and w["high"] > t, "expected a boss on the stock top")
            roots[i] = (
                "boss",
                dict(x=w["x"], y=w["y"], diameter=w["diameter"], height=w["high"] - t),
                [],
            )
    for i, w in enumerate(rows):
        if w["outside"]:
            continue
        require(0 <= w["low"] < w["high"], "invalid cut depth")
        values = {k: w[k] for k in ("x", "y", "diameter")}
        kind = "hole"
        if w["low"] > 0:
            kind = "pocket"
            values["recess"] = w["high"] - w["low"]
        if w["high"] == t:
            roots[i] = (kind, values, [])
            continue
        matches = [
            j
            for j, (k, v, _) in roots.items()
            if k == "boss"
            and rows[j]["high"] == w["high"]
            and math.hypot(v["x"] - w["x"], v["y"] - w["y"]) + w["diameter"] / 2 < v["diameter"] / 2
        ]
        require(len(matches) == 1, "missing or ambiguous parent boss")
        j = matches[0]
        for axis in "xy":
            values[axis] -= rows[j][axis]
        roots[j][2].append((i, "boss_" + kind, values))
    return roots


def signature(group):
    return [(i, k, tuple(sorted(v))) for i, (k, v, _) in sorted(group.items())] + [
        (i, j, k, tuple(sorted(v)))
        for i, (_, _, children) in sorted(group.items())
        for j, k, v in children
    ]


def track(states, i, sx=1, sy=1):
    def fields(v):
        return tuple(sorted(dict(v, x=sx * v["x"], y=sy * v["y"]).items()))

    kind = states[0][i][0]
    root = tuple(fields(state[i][1]) for state in states)
    children = sorted(
        (k, tuple(fields(state[i][2][j][2]) for state in states))
        for j, (_, k, _) in enumerate(states[0][i][2])
    )
    return kind, root, tuple(children)


def collapse(states):
    """Only merge mirrored subtrees when all probes agree, including child motion."""
    require(
        all(signature(g) == signature(states[0]) for g in states),
        "attachment or feature type changed",
    )
    remaining = {track(states, i): i for i in states[0]}
    require(len(remaining) == len(states[0]), "duplicate tracks")
    metadata = []
    columns = [{} for _ in states]
    for key in sorted(remaining, reverse=True):
        if key not in remaining:
            continue
        i = remaining[key]
        for mirror in ("both", "x", "y", "none"):
            keys = [track(states, i, sx, sy) for sx, sy in geo._signs(mirror)]
            if len(set(keys)) == len(keys) and all(k in remaining for k in keys):
                for k in keys:
                    del remaining[k]
                break
        parent = len(metadata) + 1
        metadata.append(dict(kind=key[0], mirror=mirror))
        for kind, _ in key[2]:
            metadata.append(dict(kind=kind, mirror="none", parent=parent))
        for j, out in enumerate(columns):
            for index, v in enumerate([key[1][j], *[child[j] for _, child in key[2]]], parent - 1):
                out.update({f"f{index}_{k}": value for k, value in v})
    return metadata, columns


def discrepancy(a, b):
    """Maximum scalar error after one-to-one matching, with no row identity assumption."""
    require(len(a) == len(b), "wrong number of walls")
    errors = np.array(
        [
            [
                max(abs(x[k] - y[k]) for k in FIELDS) if x["outside"] == y["outside"] else np.inf
                for y in b
            ]
            for x in a
        ]
    )
    return float(errors[linear_sum_assignment(errors)].max())


def recover(data):
    require(
        type(data) is dict
        and set(data) == {"schema", "tolerance_mm", "travel_mm", "states"}
        and data["schema"] == SCHEMA,
        "wrong observation schema",
    )
    tol, travel = data["tolerance_mm"], data["travel_mm"]
    require(
        all(
            type(v) in (int, float) and 0 < v <= limit for v, limit in ((tol, 0.01), (travel, 1000))
        ),
        "invalid measurement or travel bound",
    )
    states = data["states"]
    require(type(states) is list and 1 <= len(states) <= 128, "invalid state count")
    for state in states:
        validate(state)
    names = sorted(states[0]["parameters"])
    require(
        len(states) >= len(names) + 4 and all(sorted(s["parameters"]) == names for s in states),
        "need redundant probes of the same drivers",
    )
    base = states[0]["walls"]
    aligned = [base] + [align(base, s["walls"], travel) for s in states[1:]]
    x = np.array([[s["parameters"][k] for k in names] for s in states])
    y = np.array([[w[k] for w in rows for k in FIELDS] for rows in aligned])
    fitted = snap(x, y, tol).reshape(len(states), len(base), len(FIELDS))
    # Suppress floating roundoff when comparing reflected and attached tracks.
    nominal = [
        [
            dict(
                outside=w["outside"], **dict(zip(FIELDS, map(float, np.round(v, 10)), strict=True))
            )
            for w, v in zip(base, row, strict=True)
        ]
        for row in fitted
    ]
    structures = [groups(row, s["parameters"]) for row, s in zip(nominal, states, strict=True)]
    metadata, fields = collapse(structures)
    request, report = rec.recover(
        dict(
            groups=metadata,
            states=[
                dict(parameters=s["parameters"], fields=f)
                for s, f in zip(states, fields, strict=True)
            ],
        )
    )
    require(not report["excluded_observations"], "inconsistent local track")
    errors = []
    for s in states:
        rec.edit(request, s["parameters"])
        errors.append(discrepancy(s["walls"], walls(request, s["parameters"])))
    require(max(errors) <= tol + 1e-9, "reconstructed graph failed measurement replay")
    return request, dict(
        review_required=True,
        private=True,
        states=len(states),
        walls=len(base),
        groups=len(metadata),
        attached=sum("parent" in g for g in metadata),
        mirrored=sum(g["mirror"] != "none" for g in metadata),
        maximum_error_mm=max(errors),
    )


def main():
    from .organic16 import unique

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.measurements.read_text(), object_pairs_hook=unique)
    try:
        request, report = recover(data)
    except ValueError as exc:
        request = None
        report = dict(review_required=True, private=True, reason=str(exc))
    a.output.mkdir(mode=0o700, parents=True)
    tools34.save(a.output / "review.json", dict(report, source=tools34.digest(a.measurements)))
    if request is None:
        raise SystemExit("Please review measurements")
    tools34.save(a.output / "request.json", request)


if __name__ == "__main__":
    os.umask(0o077)
    main()
