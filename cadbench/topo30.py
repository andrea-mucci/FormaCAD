"""Learn which coarse topology to preserve when projecting a neural field."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn

from . import field28, field29, grid28, observations23, organic16
from .organic16_mesh import check

SCHEMA = "formacad.topo30.v1"
WIDTH = 16


class Ranker(nn.Module):
    """Estimate relative candidate cost. Lower is better."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(((x - self.mean) / self.scale).clamp(-4, 4)).squeeze(-1)


def load(path, weights):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA, "wrong topology checkpoint")
    check(state["weights"] == organic16.digest(weights.read_bytes()), "field checkpoint mismatch")
    model = Ranker()
    model.load_state_dict(state["model"])
    check(
        all(torch.isfinite(v).all() for v in model.state_dict().values())
        and (model.scale > 0).all(),
        "invalid ranker",
    )
    return model.eval()


def clean(mask):
    """Remove tiny fragments and enclosed bubbles, keeping edge-connected exterior air."""
    labels, _ = ndi.label(mask)
    sizes = np.bincount(labels.ravel())
    threshold = min(32, max(1, int(mask.sum() * 0.001)))
    solid = mask & (sizes[labels] > threshold)
    if not solid.any():
        return mask.copy()
    air, _ = ndi.label(~np.pad(solid, 1), np.ones((3,) * 3))
    fill = np.bincount(air.ravel()) <= threshold
    fill[[0, air[0, 0, 0]]] = False
    return solid | fill[air[1:-1, 1:-1, 1:-1]]


def candidates(prob):
    """Include identity, a fixed smoothing control and conservative shape alternatives."""
    check(
        prob.ndim == 3
        and len(prob) > 0
        and prob.shape == (len(prob),) * 3
        and np.isfinite(prob).all()
        and ((prob >= 0) & (prob <= 1)).all(),
        "invalid parent",
    )
    raw = prob >= 0.5
    check(raw.any(), "empty prediction")
    yield "original", raw
    yield "clean", clean(raw)
    for width in (0.9, 1.5):
        smooth = ndi.gaussian_filter(prob.astype(np.float32), width, mode="nearest")
        for threshold in (0.5, 0.43, 0.57):
            mask = smooth >= threshold
            yield f"smooth-{width}-{threshold}", clean(mask) if mask.any() else raw
    for name, op in (("close", ndi.binary_closing), ("open", ndi.binary_opening)):
        mask = op(np.pad(raw, 1))[1:-1, 1:-1, 1:-1]
        yield name, clean(mask) if mask.any() else raw


def features(prob, masks):
    raw = prob >= 0.5
    size = raw.sum()
    check(size > 0, "empty prediction")
    original = field29.signature(raw)
    context = [*np.log1p(original), raw.mean(), np.mean(abs(prob - 0.5) < 0.25)]
    rows = []
    signatures = []
    for mask in masks:
        sig = field29.signature(mask)
        signatures.append(sig)
        diff = mask != raw
        boundary = ndi.binary_dilation(mask) ^ ndi.binary_erosion(mask)
        labels, _ = ndi.label(mask)
        sizes = np.bincount(labels.ravel())[1:]
        rows.append(
            [
                *context,
                *np.log1p(sig),
                mask.mean(),
                boundary.sum() / size,
                sizes.max() / mask.sum(),
                (diff & mask).sum() / size,
                (diff & raw).sum() / size,
                abs(prob[diff] - 0.5).sum() / size,
                np.mean(abs(prob[boundary] - 0.5)),
                np.count_nonzero(diff & (abs(prob - 0.5) > 0.35)) / size,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32), signatures


@torch.inference_mode()
def rank(ranker, prob, masks):
    x, _ = features(prob, masks.values())
    costs = ranker(x)
    check(torch.isfinite(costs).all(), "nonfinite rank scores")
    name = list(masks)[int(costs.argmin())]
    return name, masks[name]


def choose(ranker, prob):
    return rank(ranker, prob, dict(candidates(prob)))


def refine(prob, ids, children, mask):
    """Change the starting topology while keeping the Gen-29 evidence target fixed."""
    check(mask.dtype == bool and mask.shape == prob.shape and mask.any(), "invalid parent mask")
    raw = grid28.materialize(prob.astype(np.float32), ids, children)
    check(np.isfinite(raw).all() and ((raw >= 0) & (raw <= 1)).all(), "invalid scores")
    target = 0.6 * raw + 0.4 * ndi.gaussian_filter(raw, 0.72, mode="nearest")
    initial = mask.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    final = field29.project(initial, target >= 0.5)
    sig = field29.signature(mask)
    check(field29.signature(final) == sig, "topology changed during refinement")
    return np.where(final, np.maximum(target, 0.55), np.minimum(target, 0.45)), dict(
        topology=sig,
        original_topology=field29.signature(prob >= 0.5),
        parent_changes=int(np.count_nonzero(mask != (prob >= 0.5))),
        flips=int(np.count_nonzero(initial != final)),
        blocked=int(np.count_nonzero(final != (target >= 0.5))),
    )


def predict(field_model, ranker, arrays):
    prob, info, ids, children = field28.detail(field_model, arrays)
    name, mask = choose(ranker, prob)
    scores, details = refine(prob, ids, children, mask)
    return scores, {**info, **details, "candidate": name}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    for key in ("weights", "ranker", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with np.load(args.input, allow_pickle=False) as arrays:
        _, _, _, center, span = observations23.frame(arrays)
        scores, info = predict(field28.load(args.weights), load(args.ranker, args.weights), arrays)
    mesh = field29.surface(scores, center, span)
    field29.write_stl(args.output, mesh)
    print(
        json.dumps(
            dict(
                **info,
                triangles=len(mesh),
                warning="Experimental preview only. Check topology and geometry independently.",
            ),
            indent=2,
        )
    )
