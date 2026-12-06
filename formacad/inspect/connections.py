"""Trace channel endpoints in a registered solid and check paired drawing limits."""

import formacad.solvers.channel_repair as channel_repair_module
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import formacad.inspect.measurements as measurements_module
import formacad.data.sources as sources_module
import formacad.solvers.metric_fit as metric_fit_module
from formacad.eval.occupancy_benchmark import digest
from formacad.data.mesh_io import check


def trace(shape):
    """Flood non-cap faces by shared topological edges. Never infer links by proximity."""
    measured = metric_fit_module.measure(shape)
    return links(shape, measured)


def links(shape, measured):
    low, high = [row[2] for row in measured["bounds"]]
    walls, ports = [], []
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            walls.append(set(face.Edges()))
            continue
        z = metric_fit_module.bounds(face)[:, 2].mean()
        if abs(z - high) < 1e-5 or abs(z - low) < 1e-5:
            side = "top" if abs(z - high) < 1e-5 else "bottom"
            ports.append(("outside_" + side, face.outerWire()))
            ports.extend((side, w) for w in face.innerWires())
        else:
            ports.append(("floor", face.outerWire()))

    components = []
    while walls:
        edges = walls.pop()
        while (i := next((i for i, e in enumerate(walls) if e & edges), None)) is not None:
            edges.update(walls.pop(i))
        components.append((edges, {}))
    for name, wire in ports:
        owners = [c for edges, c in components if set(wire.Edges()) <= edges]
        check(len(owners) == 1 and name not in owners[0], "split or branching passage")
        owners[0][name] = dict(
            zip(measurements_module.FEATURE, metric_fit_module.feature(wire), strict=True)
        )

    result = []
    for _, ends in components:
        if set(ends) == {"outside_top", "outside_bottom"}:
            continue
        check(set(ends) in ({"top", "bottom"}, {"top", "floor"}), "unsupported wall connections")
        end = "bottom" if "bottom" in ends else "floor"
        result.append(dict(top=ends["top"], end=end, terminal=ends[end]))
    check(len(result) == len(measured["top"]), "incomplete passage graph")
    return sorted(result, key=lambda r: (r["top"]["x"], r["top"]["y"]))


def assignment(matrix):
    i, j = linear_sum_assignment(~matrix)
    return j.tolist() if matrix[i, j].all() else None


def decide(observed, spec):
    """Require a unique nominal pairing and enough margin for every requested scalar."""
    check(type(spec) is dict and set(spec) == {"guard_mm", "channels"}, "invalid drawing")
    g, rows = spec["guard_mm"], spec["channels"]
    check(measurements_module.finite(g) and g >= 0, "invalid guard")
    check(type(rows) is list and 1 <= len(rows) <= 128, "invalid channel count")
    for row in rows:
        check(
            type(row) is dict
            and set(row) == {"top", "end", "terminal"}
            and row["end"] in ("floor", "bottom"),
            "invalid channel",
        )
        for side in ("top", "terminal"):
            measurements_module.limits(row[side], measurements_module.FEATURE)
    if len(rows) != len(observed):
        return dict(status="wrong_count")

    def margin(r, o):
        if r["end"] != o["end"]:
            return None
        return min(
            min(o[s][k] - lo, hi - o[s][k])
            for s in ("top", "terminal")
            for k, (lo, hi) in r[s].items()
        )

    margins = [[margin(r, o) for o in observed] for r in rows]
    ok = np.array([[m is not None and m >= 0 for m in row] for row in margins])
    pairs = assignment(ok)
    if pairs is None:
        return dict(status="outside_limits", margins_mm=margins)
    for i, j in enumerate(pairs):
        other = ok.copy()
        other[i, j] = False
        if assignment(other) is not None:
            return dict(status="ambiguous", margins_mm=margins)
    minimum = min(margins[i][j] for i, j in enumerate(pairs))
    return dict(
        status="within_limits" if minimum >= g else "inside_guard",
        observed_by_request=pairs,
        minimum_margin_mm=minimum,
        margins_mm=margins,
    )


def reference(channels, tolerance, guard=0):
    """Build test limits from independent nominal endpoints, reversing row order."""
    check(measurements_module.finite(tolerance) and tolerance > 0, "invalid tolerance")

    def intervals(row):
        return {k: [v - tolerance, v + tolerance] for k, v in row.items()}

    return dict(
        guard_mm=guard,
        channels=[
            dict(top=intervals(c["top"]), end=c["end"], terminal=intervals(c["terminal"]))
            for c in reversed(channels)
        ],
    )


def run(step, drawing_path, output):
    inputs = [step, drawing_path]
    before = list(map(digest, inputs))
    spec = json.loads(drawing_path.read_text(), object_pairs_hook=sources_module.unique)
    observed = trace(channel_repair_module.reopen(step))
    result = decide(observed, spec)
    check(before == list(map(digest, inputs)), "changed inputs")
    with output.open("x") as f:
        json.dump(
            dict(
                private=True,
                review_required=True,
                units="mm",
                step=before[0],
                drawing_hash=before[1],
                drawing=spec,
                observed=observed,
                **result,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
    return result["status"]


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", type=Path, required=True)
    p.add_argument("--drawing", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    status = run(a.step, a.drawing, a.output)
    print(status)
    raise SystemExit(0 if status == "within_limits" else 2)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {"drawing": "measurements_module", "organic16": "sources_module", "audit": "metric_fit_module"},
)
