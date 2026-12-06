"""Rank single-driver alternatives by learned feasibility, then verify before review."""

from decimal import Decimal
from functools import cache
from hashlib import sha256
from itertools import combinations
from math import atan, hypot
from pathlib import Path

import torch
from torch import nn

from . import affine, dialog11, repair7, repair11, unified_geometry
from .hybrid_native import graph_digest, require

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/repair12.pt"
KINDS = {"hole", "pocket", "boss", "rectangle"}
# A cheap summary across all variants. Box and radial estimates deliberately
# disagree on diagonal collisions and rectangular corners. Neither checks a solid.
FIELDS = ("size", "floor", "edge", "box_gap", "inner_gap", "outer_gap", "round_gap")


def margins(q):
    values = dict.fromkeys(FIELDS, 1000.0)
    for edit in [{}, *q.get("edits", [])]:
        p = affine.expand_parameters(q, edit)
        w, d, h = p["width"], p["depth"], p["thickness"]
        values["size"] = min(values["size"], w, d, h)
        profiles = []
        for kind, x, y, dims in unified_geometry._instances(q, p):
            values["size"] = min(values["size"], *dims.values())
            if kind == "pocket":
                values["floor"] = min(values["floor"], h - dims["recess"])
            if kind == "rectangle":
                a, b = dims["length"] / 2, dims["width"] / 2
                outer = hypot(a, b)
            else:
                a = b = outer = dims["diameter"] / 2
            values["edge"] = min(values["edge"], w / 2 - abs(x) - a, d / 2 - abs(y) - b)
            profiles.append((x, y, a, b, outer, kind != "rectangle"))
        for (x, y, a, b, r, c), (u, v, e, f, s, t) in combinations(profiles, 2):
            dx, dy = abs(x - u), abs(y - v)
            dist = hypot(dx, dy)
            values["box_gap"] = min(values["box_gap"], max(dx - a - e, dy - b - f))
            inner = dist - min(a, b) - min(e, f)
            values["inner_gap"] = min(values["inner_gap"], inner)
            values["outer_gap"] = min(values["outer_gap"], dist - r - s)
            if c and t:
                values["round_gap"] = min(values["round_gap"], inner)
    return [values[k] for k in FIELDS]


def encode(row):
    # Signed distances in mm with extra resolution near zero.
    return [atan(v) for v in row]


def network():
    return nn.Sequential(
        nn.Linear(len(FIELDS), 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
    )


@cache
def load():
    data = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    require(data["fields"] == FIELDS, "Unexpected correction model schema.")
    net = network()
    net.load_state_dict(data["state"])
    return net.eval(), data["training"], sha256(WEIGHTS.read_bytes()).hexdigest()


def changed(q, key, value):
    return q | dict(parameters=q["parameters"] | {key: value})


def grid(q, key, target, step, n):
    for i in range(1, n + 1):
        for sign in (-1, 1):
            delta = sign * i * step
            x = Decimal(str(target)) + delta
            if float(x) != q["parameters"][key]:
                yield i, x, delta


def priority(q, key, points, method):
    rows = []
    for _, x, _ in points:
        try:
            rows.append(margins(changed(q, key, float(x))))
        except ValueError:
            # Out-of-range drivers or expanded values remain in the fallback scan.
            rows.append([-1000.0] * len(FIELDS))
    if method == "boxes":
        return [float(min(r[:4]) > 0.01) for r in rows]
    require(method == "learned", "Unknown correction policy.")
    if not rows:
        return []
    net, _, _ = load()
    with torch.inference_mode():
        return net(torch.tensor([encode(r) for r in rows])).sigmoid().flatten().tolist()


def suggest(state, tolerance, step, *, method="learned"):
    """Try predicted feasible radii nearest first, then the remainder. Return verified ties."""
    limit, spacing = repair11.distance(tolerance), repair11.distance(step)
    n = int(limit // spacing)
    require(1 <= n <= 100, "Choose a step giving 1 to 100 increments within the tolerance.")
    key, trial = repair11.rejected_target(state)
    requested = trial["parameters"][key]
    q = state["request"]
    require(
        "finish" not in q and all(f["kind"] in KINDS for f in q["features"]),
        "Learned ranking supports plain plates with holes, windows, pockets and bosses. Use /fit for other features.",
    )
    failure = repair7.verify(trial)
    require(
        not failure["ok"],
        "The proposed solid is valid. Resolve the wording or review decision first.",
    )
    points = list(grid(q, key, requested, spacing, n))
    scores = priority(q, key, points, method)
    groups = {}
    for (i, x, delta), score in zip(points, scores, strict=True):
        groups.setdefault(i, []).append((x, delta, score))
    order = sorted(groups, key=lambda i: (not any(s >= 0.5 for _, _, s in groups[i]), i))
    report = dict(
        method=method,
        weights_sha256=load()[2] if method == "learned" else None,
        state_sha256=graph_digest(state),
        field=key,
        requested_mm=requested,
        tolerance_mm=float(limit),
        step_mm=float(spacing),
        failure=failure,
        grid_points=len(points),
        radius_order=order,
        nearest_certified=False,
        attempts=[],
        choices=[],
    )
    before = affine.expand_parameters(q)
    remaining = set(order)
    for i in order:
        remaining.remove(i)
        for x, delta, score in groups[i]:
            candidate = changed(q, key, float(x))
            checked = repair7.verify(candidate)
            report["attempts"].append(
                dict(value_mm=float(x), radius=i, score=round(score, 5), **checked)
            )
            if checked["ok"]:
                after = affine.expand_parameters(candidate)
                report["choices"].append(
                    dict(
                        value_mm=float(x),
                        delta_mm=float(delta),
                        changed_mm={k: [before[k], v] for k, v in after.items() if v != before[k]},
                        command=f"set parameter {key} to {x:f} mm",
                    )
                )
        if report["choices"]:
            report["nearest_certified"] = not any(j < i for j in remaining)
            break
    return report


def apply(state, report, index):
    """Replay the learned search and apply only an explicitly selected verified command."""
    require(
        type(index) is int and 1 <= index <= len(report.get("choices", [])),
        "Choose a listed alternative.",
    )
    require(
        report.get("state_sha256") == graph_digest(state),
        "The conversation changed. Repeat the search.",
    )
    fresh = suggest(state, report["tolerance_mm"], report["step_mm"])
    require(report == fresh, "Alternatives changed. Repeat the search.")
    choice = fresh["choices"][index - 1]
    result = dialog11.turn(state, choice["command"])
    expected = changed(state["request"], fresh["field"], choice["value_mm"])
    require(
        result["status"] == "applied" and result["request"] == expected,
        "Correction could not be reproduced. No change applied.",
    )
    return result
