"""Fit the Gen-30 topology ranker on synthetic training designs only."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import field29, organic16, topo30
from .organic16_mesh import check


def dataset(folder, weights, training):
    manifest = json.loads((folder / "manifest.json").read_text())
    check(
        manifest["split"] in (("train",) if training else ("synthetic", "real", "bridge")),
        "wrong split",
    )
    check(
        manifest["weights"] == organic16.digest(weights.read_bytes()), "field checkpoint mismatch"
    )
    paths = sorted(folder.glob("case-*.npz"))
    check(len(paths) == manifest["count"] > 0, "incomplete cache")
    return paths


def example(prob, truth):
    masks = list(dict(topo30.candidates(prob)).values())
    x, sigs = topo30.features(prob, masks)
    ref = field29.signature(truth)
    # Exact intersection with a repeated parent on the 128³ grid.
    n = len(prob)
    occupied = truth.reshape(n, 2, n, 2, n, 2).sum((1, 3, 5))
    losses = []
    for mask, sig in zip(masks, sigs, strict=True):
        hit = occupied[mask].sum()
        iou = hit / (truth.sum() + 8 * mask.sum() - hit)
        error = abs(np.array(sig) - ref)
        losses.append(8 * (1 - iou) + np.log1p(error).sum() + 0.5 * (error > 0).sum())
    y = torch.tensor(losses, dtype=torch.float32)
    return x, y - y[0]


def fit(x, y, steps=400):
    torch.manual_seed(3001)
    model = topo30.Ranker()
    model.mean.copy_(x.mean((0, 1)))
    model.scale.copy_(x.std((0, 1), unbiased=False).clamp_min(1e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    for _ in range(steps):
        pred = model(x)
        loss = F.smooth_l1_loss(pred - pred[:, :1], y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def train(folder, weights, output):
    torch.set_num_threads(1)
    rows = []
    keys = set()
    for i, path in enumerate(dataset(folder, weights, True)):
        with np.load(path, allow_pickle=False) as data:
            check(str(data["project"]) == str(400 + i), "unexpected training design")
            truth = data["truth"]
            key = organic16.digest(np.packbits(truth).tobytes())
            check(key not in keys, "duplicate training shape")
            keys.add(key)
            rows.append(example(data["prob"], truth))
    x, y = map(torch.stack, zip(*rows, strict=True))
    model = fit(x, y)
    with output.open("xb") as stream:
        torch.save(
            dict(
                schema=topo30.SCHEMA,
                weights=organic16.digest(weights.read_bytes()),
                training=sorted(keys),
                model=model.state_dict(),
            ),
            stream,
        )
    print(len(keys), "training designs,", sum(v.numel() for v in model.parameters()), "parameters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "weights", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    os.umask(0o077)
    train(**vars(parser.parse_args()))
