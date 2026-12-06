"""Matched topology and occupancy training on native local patches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F

from . import field26, field26_train as sensors, field27, field27_train as old, field28
from .organic16_mesh import check

STEPS = 800


def shape(i, test):
    rng = np.random.default_rng([27, int(test), i])
    solid = old.thin(rng) if i % 3 == 2 else sensors.geometry(rng, i % 3)
    return rng, solid, sensors.sensors(solid, rng, 1024 if test else 2048)


def sample(i):
    rng, solid, obs = shape(i, False)
    q = field26.grid(64)
    y = solid(q.reshape(-1, 3)).reshape((64,) * 3)
    key = hashlib.sha256(np.packbits(y).tobytes()).hexdigest()
    band = ndi.binary_dilation(y) ^ ndi.binary_erosion(y)
    anchors = np.r_[rng.choice(np.flatnonzero(band), 112), rng.integers(y.size, size=48)]
    centers = q.reshape(-1, 3)[anchors]
    offset = np.indices((3,) * 3).reshape(3, -1).T - 1
    fine = np.arange(len(anchors)) % 2 == 1
    centers[fine] += rng.choice([-1, 1], size=(fine.sum(), 3)) / 256
    side = np.where(fine, 128, 64)[:, None, None]
    centers = np.clip(centers, 1.5 / side[:, 0], 1 - 1.5 / side[:, 0])
    xyz = (centers[:, None] + offset / side).reshape(-1, 3)
    return (
        field27.evidence(*obs, xyz).reshape(-1, 27, field27.WIDTH),
        solid(xyz).reshape(-1, 27),
        key,
    )


def euler(p):
    """Expected Euler characteristic of the face-connected voxel-center complex."""
    p = p.reshape(-1, 3, 3, 3)
    x = p[:, 1:] * p[:, :-1]
    y = p[:, :, 1:] * p[:, :, :-1]
    z = p[:, :, :, 1:] * p[:, :, :, :-1]
    xy = x[:, :, 1:] * x[:, :, :-1]
    xz = x[:, :, :, 1:] * x[:, :, :, :-1]
    yz = y[:, :, :, 1:] * y[:, :, :, :-1]
    xyz = xy[:, :, :, 1:] * xy[:, :, :, :-1]

    def total(a):
        return a.sum((1, 2, 3))

    return (
        total(p) - total(x) - total(y) - total(z) + total(xy) + total(xz) + total(yz) - total(xyz)
    )


def topology(p, y):
    # Compare topology in both material and empty space. Also penalize local
    # discontinuities even when independent errors cancel in the Euler sum.
    loss = sum(F.smooth_l1_loss(euler(a), euler(b)) for a, b in ((p, y), (1 - p, 1 - y))) / 2
    a, b = p.reshape(-1, 3, 3, 3), y.reshape(-1, 3, 3, 3)
    return loss + sum(F.mse_loss(a.diff(dim=d), b.diff(dim=d)) for d in (1, 2, 3)) / 3


def fit(parent, x, y, weight, steps=STEPS):
    model = field27.load(parent).train()
    gen = torch.Generator().manual_seed(2801)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0007)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)
    for _ in range(steps):
        idx = torch.randint(len(y), (64,), generator=gen)
        logits = model(x[idx]).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y[idx])
        if weight:
            loss = loss + weight * topology(logits.sigmoid(), y[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        sched.step()
    return model.eval()


def train(parent, output, workers):
    state = old.synthetic(parent, field27.SCHEMA)
    output.mkdir(parents=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = []
        for row in pool.map(sample, range(192)):
            rows.append(row)
            if len(rows) % 16 == 0:
                print("sampled", len(rows), flush=True)
    xs, ys, keys = zip(*rows, strict=True)
    check(list(keys) == state["training"] and len(set(keys)) == 192, "changed training population")
    x = torch.from_numpy(np.concatenate(xs))
    y = torch.from_numpy(np.concatenate(ys)).float()
    for name, weight in [("model", 0.24), ("control", 0.0)]:
        model = fit(parent, x, y, weight)
        torch.save(
            dict(
                schema=field28.SCHEMA,
                model=model.state_dict(),
                training=list(keys),
                parent=hashlib.sha256(parent.read_bytes()).hexdigest(),
                topology_weight=weight,
            ),
            output / (name + ".pt"),
        )
        print(name, "ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    os.umask(0o077)
    torch.set_num_threads(1)
    train(**vars(parser.parse_args()))
