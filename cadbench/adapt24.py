"""Private section adaptation with a frozen shared encoder and unchanged loft/edit paths."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from . import intake24, organic16 as o, unified22, unified24, unified24_train as train
from .organic16_mesh import check


def fit(model, real, replay, steps=100):
    rng = torch.Generator().manual_seed(2404)
    common = set(unified22.Model().state_dict())
    for name, p in model.named_parameters():
        p.requires_grad_(name not in common)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0003)
    model.train()
    for _ in range(steps):
        batches = []
        for x, y in (real, replay):
            idx = torch.randint(len(y), (16,), generator=rng)
            batches.append((x[idx], y[idx]))
        x, y = map(torch.cat, zip(*batches, strict=True))
        logits = model.sections(x, torch.ones(len(y), 2, dtype=torch.bool))
        loss = F.cross_entropy(logits.reshape(-1, 4), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def run(weights, batch, protected, data, output):
    x, y = intake24.load(batch, protected)
    real = (
        torch.from_numpy(x).flatten(0, 1).float(),
        torch.from_numpy(y).long().repeat_interleave(2, 0),
    )
    sets = [train.read(data / (name + ".pt"))[:2] for name in ("train", "mixed")]
    points, labels = map(torch.cat, zip(*sets, strict=True))
    check(len(labels) == 820, "expected standard synthetic rehearsal set")
    replay = points, torch.stack((labels // 4, labels % 4), -1)
    model = fit(unified24.load(weights), real, replay)
    output.mkdir(parents=True)
    state = train.read(weights)
    for k, v in unified22.Model().state_dict().items():
        check(torch.equal(state["model"][k], model.state_dict()[k]), "shared weights changed")
    torch.save(dict(state, model=model.state_dict(), private=True), output / "model.pt")
    o.write(
        output / "manifest.json",
        dict(
            meshes=len(x),
            steps=100,
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            parent=o.digest(weights.read_bytes()),
            batch=o.digest((batch / "train/manifest.json").read_bytes()),
            protected_indexes=[o.digest((r / "index.jsonl").read_bytes()) for r in protected],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "batch", "data", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--protected", nargs="+", required=True, type=Path)
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
