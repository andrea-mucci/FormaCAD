"""Learn periodic control point offsets from synthetic upright contours only."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import geometry21_data as data, generate24, spline25 as s, organic16 as o
from .organic16_mesh import targets


def nearest(q, loops):
    a = np.concatenate(loops)
    d = np.concatenate([np.roll(p, -1, axis=0) - p for p in loops])
    delta = q[:, None] - a
    t = np.clip((delta * d).sum(-1) / np.maximum(1e-16, (d * d).sum(-1)), 0, 1)
    xy = a + d * t[:, :, None]
    return xy[np.arange(len(q)), np.linalg.norm(xy - q[:, None], axis=-1).argmin(1)]


def examples(i, test):
    source, _ = data.design(i, test=test)
    tri = data.mesh(source)
    _, arrays = targets(tri)
    try:
        recipe = generate24.decode(arrays)
    except ValueError:
        return []
    if sum(1 for _ in s.contours(recipe)) > 32:
        return []
    x, frames = s.features(arrays, recipe)
    v, index = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    f = index.reshape(-1, 3)
    zmin, zmax = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
    out = []
    for features, (q, step, n), (_, z, _, hole) in zip(x, frames, s.contours(recipe), strict=True):
        loops = s.sec.trace(v, f[(zmin < z) & (z < zmax)], z)
        loops = [r for r in loops if (s.sec.area(r) < 0) == hole]
        if not loops:
            continue
        delta = (nearest(q, loops) - q) / step
        if np.linalg.norm(delta, axis=1).mean() > 0.5:
            continue
        out.append((features, (q - q.mean(0)) / step, n, delta))
    return out


def dataset(count, test):
    rows = []
    designs = 0
    for i in range(count):
        batch = examples(i, test)
        if batch:
            designs += 1
        rows.extend(batch)
        if (i + 1) % 20 == 0:
            print("test" if test else "train", i + 1, flush=True)
    return tuple(
        torch.tensor(np.stack(a), dtype=torch.float32) for a in zip(*rows, strict=True)
    ), designs


def error(q, n, delta, offset):
    poles = q + n * offset[:, :, None]
    knots = (poles.roll(1, 1) + 4 * poles + poles.roll(-1, 1)) / 6
    return (knots - q - delta).norm(dim=-1)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(2505)
    train, used = dataset(160, False)
    x, q, n, delta = train
    model = s.Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(800):
        idx = torch.randint(len(x), (64,))
        shift = model(x[idx])
        residual = error(q[idx], n[idx], delta[idx], shift)
        loss = torch.nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual), beta=0.05)
        loss = loss + 0.015 * (shift - shift.roll(1, 1)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(dict(schema=s.SCHEMA, poles=s.N, model=model.state_dict()), output / "model.pt")
    print("saved", flush=True)
    (tx, tq, tn, td), tested = dataset(40, True)
    with torch.no_grad():
        pred = s.load(output / "model.pt")(tx)
        result = dict(
            training_candidates=160,
            training_designs=used,
            training_rings=len(x),
            test_candidates=40,
            test_designs=tested,
            test_rings=len(tx),
            steps=800,
            seed=2505,
            parameters=sum(p.numel() for p in model.parameters()),
            metric="Mean knot distance to nearest matching source contour point at the original polygon sample, divided by pole spacing. Eligible rings only.",
            uniform=float(error(tq, tn, td, torch.zeros_like(pred)).mean()),
            learned=float(error(tq, tn, td, pred).mean()),
        )
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(2)
    print(run(p.parse_args().output))
