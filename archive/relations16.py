"""Rank review choices from geometry. Suggestions never change the supplied graph."""

from functools import lru_cache
from pathlib import Path
import math

import torch
from torch import nn

from . import affine
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/relations16.pt"
SCHEMA = "formacad.relationship-ranker.v1"
FIELDS = ("x", "y", "diameter", "length", "width", "recess", "height")
DIM = len(FIELDS) + 13


class Ranker(nn.Module):
    """A shared scorer for source edges, with independence as the zero logit."""

    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Linear(DIM, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, x):
        # First channel distinguishes a candidate edge from independence.
        return self.edge(x).squeeze(-1) * x[..., 0]


@lru_cache(maxsize=3)
def _load(path, mtime):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved.get("schema") == SCHEMA, "Use a Gen-16 relationship checkpoint.")
    with torch.random.fork_rng(devices=[]):
        net = Ranker()
    net.load_state_dict(saved["state"])
    return net.eval()


def load(path=WEIGHTS):
    path = Path(path)
    return _load(path, path.stat().st_mtime_ns)


def context(a):
    q = a["request"]
    values = affine.expand_parameters(q)
    fs = q["features"]
    points = [(values[f["x"]], values[f["y"]]) for f in fs]
    nearest = [
        min((math.dist(p, other) for j, other in enumerate(points) if j != i), default=1)
        for i, p in enumerate(points)
    ]
    return values, fs, points, nearest


def edge(ctx, choice, evidence, source):
    if source == "independent":
        return [0.0] * DIM
    values, fs, points, nearest = ctx
    key = choice["key"]
    owner, field = key.split("_", 1)
    i = int(owner[1:]) - 1
    j = int(source.split("_", 1)[0][1:]) - 1
    x, y = points[i]
    u, v = points[j]
    d = max(math.dist(points[i], points[j]), 1e-6)
    same = fs[i]["kind"] == fs[j]["kind"]
    # Do not use the preview's current link as an input. An ambiguous source
    # might already have supplied the target coordinate in that preview.
    ambiguous = "independent" not in choice["options"]
    if ambiguous and field == "x":
        x = u
    if ambiguous and field == "y":
        y = v
    # For ambiguous coordinate queries, nearest distances can depend on a
    # provisional pick. Mask them, and use just the known perpendicular axis.
    uncertain = ambiguous and field in ("x", "y")
    return [
        1,
        same,
        evidence.get(key, {}).get("shared") == source,
        ambiguous,
        (x - u) / values["width"],
        (y - v) / values["depth"],
        x > u,
        y > v,
        x == u,
        y == v,
        0 if uncertain else min(nearest[i] / d, 1),
        0 if uncertain else min(nearest[j] / d, 1),
        1 / max(1, len(choice["options"]) - 1),
        *(field == name for name in FIELDS),
    ]


def inputs(a):
    ctx = context(a)
    for c in a["trace"]["choices"]:
        if len(c["options"]) > 1:
            yield c, [edge(ctx, c, a["trace"]["evidence"], s) for s in c["options"]]


def cyclic(parents, key, source):
    seen = {key}
    while source != "independent":
        if source in seen:
            return True
        seen.add(source)
        source = parents.get(source, "independent")
    return False


def priority(c):
    # Required questions block export. Among them ask less decisive ones first.
    return (not c["required"], sum(p * p for p in c["scores"].values()), c["key"])


@torch.inference_mode()
def rank(proposal, path=WEIGHTS, *, net=None):
    """Return all choices, with local scores and a jointly acyclic suggestion.

    A single confirmation still needs an answer. Scores are model preferences,
    not calibrated probabilities of the writer's intent. Previously answered
    choices and explicit graph links are fixed when preventing cycles.
    """
    t = proposal["trace"]
    if not t["choices"]:
        return []
    if net is None:
        net = load(path)
    scores = {}
    for c, x in inputs(proposal):
        p = net(torch.tensor(x, dtype=torch.float32)).softmax(0).tolist()
        scores[c["key"]] = dict(zip(c["options"], p, strict=True))
    rows = [c | dict(scores=scores.get(c["key"], {c["options"][0]: 1.0})) for c in t["choices"]]
    keys = {c["key"] for c in rows}
    answers = t["answers"]
    parents = {
        k: v["source"] for k, v in proposal["request"].get("relations", {}).items() if k not in keys
    }
    parents.update(answers)
    # Keep the strongest compatible edge when reciprocal local votes disagree.
    for c in sorted(rows, key=lambda r: -max(r["scores"].values())):
        key = c["key"]
        if key in answers:
            c["suggested"] = answers[key]
            continue
        options = sorted(c["options"], key=lambda s: -c["scores"][s])
        possible = [s for s in options if not cyclic(parents, key, s)]
        require(possible, "Resolve conflicting source choices before suggesting links.")
        c["suggested"] = parents[key] = possible[0]
    return sorted(rows, key=priority)
