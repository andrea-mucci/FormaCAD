"""Fit matched private correction models on the training split only."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import feedback41 as m
from .organic16_mesh import check


def fit(x, y, mask, seed, epochs):
    check(len(x) >= 2 and epochs > 0, "need training examples and updates")
    torch.manual_seed(seed)
    net = m.Correction(x.size(1))
    net.center.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(0.001))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(32):
            pred = net(x[i])
            loss = F.smooth_l1_loss(pred[mask[i]], y[i][mask[i]], beta=0.025)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        schedule.step()
    return net.eval()


def run(dataset, output, seeds, epochs):
    check(seeds and len(set(seeds)) == len(seeds), "duplicate seeds")
    path = dataset / "manifest.json"
    before = m.digest(path)
    meta = m.data.manifest(dataset)
    x = {k: [] for k in m.ARMS}
    targets = []
    masks = []
    for row in meta["train"]:
        obs, image = m.data.read(dataset, row)
        draft = row["draft"]
        truth = m.organic28.design(row["index"])
        for k in x:
            x[k].append(m.features(draft, obs, image, k))
        targets.append(np.subtract(m.j.continuous(truth), m.j.continuous(draft)))
        masks.append(
            [k != "floor_fraction" or truth["through"] < truth["channels"] for k in m.j.RANGES]
        )
    check(m.digest(path) == before, "changed dataset")
    output.mkdir(parents=True, mode=0o700)
    for seed in seeds:
        for arm in x:
            net = fit(
                torch.from_numpy(np.stack(x[arm])),
                torch.tensor(np.stack(targets), dtype=torch.float32),
                torch.tensor(masks),
                seed,
                epochs,
            )
            checkpoint = dict(
                **m.data.PRIVATE,
                schema=m.SCHEMA,
                editor=meta["editor"],
                dataset=before,
                arm=arm,
                seed=seed,
                epochs=epochs,
                training_designs=len(targets),
                parameters=sum(p.numel() for p in net.parameters()),
            )
            torch.save(dict(**checkpoint, weights=net.state_dict()), output / f"{seed}-{arm}.pt")
            m.organic16.write(output / f"{seed}-{arm}.json", checkpoint)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[4101, 4102, 4103])
    p.add_argument("--epochs", type=int, default=90)
    run(**vars(p.parse_args()))
