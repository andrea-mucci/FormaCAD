"""Separate private attention experiment with verified museum scans and synthetic replay."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from . import adaptive25 as a, adaptive25_train as train, intake24, organic16 as o
from .organic16_mesh import check


def fit(model, real, replay, steps=100):
    rng = torch.Generator().manual_seed(2506)
    optimizer = torch.optim.AdamW(model.attention25.parameters(), lr=0.0003)
    banks = []
    for x, y in (real, replay):
        with torch.no_grad():
            banks.append((*model.evidence(x, torch.ones(len(x), 2, dtype=torch.bool)), y))
    for _ in range(steps):
        samples = []
        for bank, n in zip(banks, (16, 48), strict=True):
            ids = torch.randint(len(bank[-1]), (n,), generator=rng)
            samples.append([v[ids] for v in bank])
        x, present, values, y = map(torch.cat, zip(*samples, strict=True))
        probs, _ = model.attention25(x, present, values)
        loss = F.nll_loss((0.996 * probs + 0.001).log().reshape(-1, 4), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.attention25.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return model.eval()


def check_release(weights, root):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if state.get("private"):
        digest = o.digest((root / "bounded/index.jsonl").read_bytes())
        check(
            digest in state.get("protected_indexes", []),
            "evaluation release was not protected during adaptation",
        )


def run(weights, batch, protected, data24, extra, output):
    check(
        not torch.load(weights, map_location="cpu", weights_only=True).get("private"),
        "start from a synthetic parent",
    )
    indexes = sorted(o.digest((r / "index.jsonl").read_bytes()) for r in protected)
    x, y = intake24.load(batch, protected)
    real = (
        torch.from_numpy(x).flatten(0, 1).float(),
        torch.from_numpy(y).long().repeat_interleave(2, 0),
    )
    sx, sy = train.data(data24, extra)
    replay = sx, torch.stack((sy // 4, sy % 4), -1)
    model = fit(a.load(weights), real, replay)
    for key, v in a.load(weights).state_dict().items():
        if not key.startswith("attention25."):
            check(torch.equal(v, model.state_dict()[key]), "changed shared weights")
    output.mkdir(parents=True)
    torch.save(
        dict(
            schema=a.SCHEMA,
            sources=a.SOURCES,
            model=model.state_dict(),
            private=True,
            protected_indexes=indexes,
        ),
        output / "model.pt",
    )
    o.write(
        output / "manifest.json",
        dict(
            meshes=len(x),
            protected_indexes=indexes,
            steps=100,
            seed=2506,
            parent=o.digest(weights.read_bytes()),
            batch=o.digest((batch / "train/manifest.json").read_bytes()),
            scope="private attention experiment only",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "batch", "data24", "extra", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
