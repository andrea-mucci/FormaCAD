"""Prioritize one hypothetical stress edit, then test it. Never alter the design."""

from functools import cache
from itertools import combinations
from pathlib import Path
import torch
from torch import nn
from .design import build, compare_shapes
from .unified_geometry import compile_graph, expand_parameters, oracle

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/feedback6.pt"
BASIC = 8
DIM = 13


def supported(r):
    fs = r.get("features", [])
    if not 2 <= len(fs) <= 16 or not {"pitch_x", "pitch_y"} & r["parameters"].keys():
        return False
    seed = fs[0]
    if seed["kind"] not in ("rectangle", "hole"):
        return False
    keys = ("diameter",) if seed["kind"] == "hole" else ("length", "width")
    return all(
        f["kind"] == seed["kind"]
        and f["mirror"] == "none"
        and f["x_from"] == f["y_from"] == "center"
        and all(f[k] == seed[k] and f[k] in r["parameters"] for k in keys)
        for f in fs
    )


def trials(r):
    """One-variable stress tests. Signs and all dependent dimensions stay linked."""
    seed = r["features"][0]
    scales = {"width": [0.8], "depth": [0.8], "pitch_x": [0.70, 1.30], "pitch_y": [0.70, 1.30]}
    for k in ("diameter", "length", "width"):
        if k in seed:
            scales[seed[k]] = [1.4]
    if "finish" in r:
        scales[r["finish"]["size"]] = [1.5]
    for name, factors in scales.items():
        if name in r["parameters"]:
            for factor in factors:
                yield {name: r["parameters"][name] * factor}


def vector(r, edit):
    """Dimensionless descriptors of an edited layout, without a CAD kernel call."""
    p = expand_parameters(r, edit)
    w, d, t = [p[k] for k in ("width", "depth", "thickness")]
    f = r["features"][0]
    circle = f["kind"] == "hole"
    a, b = [p[f["diameter" if circle else k]] for k in ("length", "width")]

    def coordinate(key):
        return 0 if key == 0 else (-p[key[1:]] if key.startswith("-") else p[key])

    points = [(coordinate(g["x"]), coordinate(g["y"])) for g in r["features"]]
    finish = r.get("finish", {})
    z = p[finish["size"]] if finish else 0
    vertical = finish.get("edges") == "vertical"
    rim = 0 if vertical else z
    basic = [
        float(circle),
        float(vertical),
        float(finish.get("kind") == "fillet"),
        z / t,
        len(points) / 8,
        a / w,
        b / d,
        t / min(w, d),
    ]
    # Axis-aligned envelopes approximate round profiles and finished corners.
    gaps = [(w / 2 - abs(x) - a / 2, d / 2 - abs(y) - b / 2) for x, y in points]
    dx = min(x for x, y in gaps)
    dy = min(y for x, y in gaps)
    between = min(
        max(abs(x - u) / a - 1, abs(y - v) / b - 1) for (x, y), (u, v) in combinations(points, 2)
    )
    corner = min(x + y for x, y in gaps) - (z if vertical else 0)
    margins = [(dx - rim) / a, (dy - rim) / b, between, corner / (a + b), 1 - rim / t]
    return basic + [min(1.0, max(-1.0, v)) for v in margins]


def network(dim):
    return nn.Sequential(
        nn.Linear(dim, 24), nn.ReLU(), nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1)
    )


@cache
def load(path=WEIGHTS):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != 1:
        raise ValueError("Unsupported edit scorer")
    model = network(DIM)
    model.load_state_dict(checkpoint["state"])
    return model.eval()


@torch.inference_mode()
def risks(model, features):
    return model(torch.tensor(features, dtype=torch.float32)).flatten().sigmoid().tolist()


def verify(r, edit):
    try:
        shape = oracle(r, edit)
    except Exception as exc:
        return dict(ok=False, stage="OCCT reference", reason=str(exc)[:180])
    try:
        graph = compile_graph(r | dict(edits=[edit]))
        actual = build(graph, edit)[0]
        if not compare_shapes(actual, shape)["ok"]:
            return dict(
                ok=False, stage="comparison", reason="Compiled and reference solids differ."
            )
    except Exception as exc:
        return dict(ok=False, stage="compiler or rebuild", reason=str(exc)[:180])
    return dict(ok=True, stage="comparison", volume_mm3=round(shape.Volume(), 6))


def review(r):
    edits, features, skipped = [], [], []
    for edit in trials(r):
        try:
            values = vector(r, edit)
        except ValueError as exc:
            # A valid seed may exceed the dimension limit after a hypothetical edit.
            skipped.append(dict(edit=edit, reason=str(exc)))
            continue
        edits.append(edit)
        features.append(values)
    if not edits:
        return dict(skipped=skipped, purpose="No representable stress edit.")
    scores = risks(load(), features)
    i = max(range(len(scores)), key=scores.__getitem__)
    return dict(
        purpose="One hypothetical stress test. This edit was not applied. Scores rank failure risk and are not calibrated probabilities.",
        ranked_edits=[
            dict(edit=edits[j], score=round(scores[j], 5))
            for j in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        ],
        skipped=skipped,
        tested=edits[i],
        check=verify(r, edits[i]),
    )


def apply(proposal):
    """Add advisory diagnostics to selected and alternate readings without changing rank."""
    memo = {}

    def attach(a):
        r = a.get("request", {})
        if not supported(r):
            return a
        # search4 copies the selected request. Avoid a second kernel rebuild.
        key = str(r)
        if key not in memo:
            memo[key] = review(r)
        return a | dict(feedback=memo[key])

    result = attach(proposal)
    if "candidates" in proposal:
        result = result | dict(candidates=[attach(a) for a in proposal["candidates"]])
    return result
