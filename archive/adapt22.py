"""Private cross-modal adaptation using reviewed surfaces and synthetic rehearsal."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import (
    geometry21,
    geometry21_train,
    learn18_data,
    organic16 as o,
    thingi_source,
    transfer20,
    unified19_external,
    unified22,
    unified22_train,
)
from .organic16_mesh import check, targets
from .unified19_data import read


def independent(arrays):
    # Normalize each observation using only its own modality.
    return np.stack(
        [geometry21.observe(arrays, (mode,))[0][i] for i, mode in enumerate(("points", "views"))]
    )


def embedding(model, x, side):
    check(side in (0, 1), "unknown modality")
    tokens = model.project(x[:, side]) + model.position[:, side * 5 : (side + 1) * 5]
    y = model.encoder(torch.cat((model.cls.expand(len(x), -1, -1), tokens), dim=1))
    return F.normalize(model.norm(y[:, 0]), dim=-1)


def align(model, x):
    logits = embedding(model, x, 0) @ embedding(model, x, 1).T / 0.07
    y = torch.arange(len(x))
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


@torch.no_grad()
def retrieval(model, x):
    logits = embedding(model, x, 0) @ embedding(model, x, 1).T
    result = {}
    for name, s in [("points_to_views", logits), ("views_to_points", logits.T)]:
        # Conservative tie handling, including a collapsed representation.
        ranks = (s >= s.diagonal()[:, None]).sum(1)
        result[name] = dict(
            queries=len(x), top1=int((ranks == 1).sum()), top5=int((ranks <= 5).sum())
        )
    return result


def fit(model, real, replay, steps=150):
    from copy import deepcopy

    teacher = deepcopy(model).eval()
    words, _, _ = unified22_train.bank()
    x, mask = replay[:2]
    rng = torch.Generator().manual_seed(2204)
    check(len(real) >= 2 and steps > 0, "need multiple reviewed sources and positive steps")
    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.encoder.parameters():
        param.requires_grad_(True)
    opt = torch.optim.AdamW(model.encoder.parameters(), lr=0.0001)
    model.train()
    for _ in range(steps):
        batch = real[torch.randperm(len(real), generator=rng)[:32]]
        i = torch.randint(len(x), (24,), generator=rng)
        inputs = x[i], mask[i], words[torch.randint(len(words), (24,), generator=rng)]
        with torch.no_grad():
            old = teacher(*inputs)
        new = model(*inputs)
        preserve = sum(F.mse_loss(a, b) for a, b in zip(old, new, strict=True))
        loss = align(model, batch) + preserve
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def screened(folder, loader):
    loader(folder / "train")
    manifest = read(folder / "train/manifest.json")
    root = folder / "release"
    inventory = o.inventory(root / "inventory.jsonl")
    result = []
    for key in manifest["ids"]:
        row = inventory[key]
        check(row == manifest["provenance"][key], "training inventory changed")
        check(
            row["split"] == "train" and row.get("intended_use") == "training",
            "training review required",
        )
        result.append((root, row))
    return result


def separated(train, test):
    for field in ("asset_id", "sha256", "project_id", "family_id", "source"):
        values = {r[field] for r in train}
        check(not any(r[field] in values for r in test), "overlap with evaluation")
    for field in ("asset_id", "sha256"):
        check(len({r[field] for r in train}) == len(train), "duplicate training asset")


def observations(items, fp=None):
    features = []
    for root, row in items:
        meta, a = targets(learn18_data.triangles(root, row))
        if fp is not None:
            check(meta["normalized_sha256"] == fp[row["asset_id"]], "changed test mesh")
        features.append(independent(a))
    return torch.from_numpy(np.stack(features))


def run(weights, prior, extra, external, output, steps=150):
    from . import intake22

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    index = o.digest((external / "bounded/index.jsonl").read_bytes())
    for folder in (prior, extra):
        check(
            index in read(folder / "train/manifest.json")["protected_indexes"],
            "external index was not protected during intake",
        )
    training = screened(prior, thingi_source.load) + screened(extra, intake22.load)
    rows, fp = unified19_external.release(external)
    ids = transfer20.select(rows, 24)
    separated([r for _, r in training], list(rows.values()))
    output.mkdir(parents=True)
    real = observations(training)
    model = fit(unified22.load(weights), real, geometry21_train.dataset(540), steps)
    dest = output / "model.pt"
    torch.save(
        dict(
            schema=unified22.SCHEMA,
            kinds=geometry21.KINDS,
            intents=unified22.INTENTS,
            model=model.state_dict(),
            private=True,
        ),
        dest,
    )
    # Freeze the adapted checkpoint before extracting any evaluation observations.
    test = observations([(external, rows[k]) for k in ids], fp)
    report = dict(
        protected_index=index,
        train_ids=[r["asset_id"] for _, r in training],
        test_ids=ids,
        steps=steps,
        parent_sha256=o.digest(weights.read_bytes()),
        weights_sha256=o.digest(dest.read_bytes()),
        before=retrieval(unified22.load(weights), test),
        after=retrieval(unified22.load(dest), test),
        scope="Private. Same-object matching on the fixed external gallery. No natural-language or CAD accuracy claim.",
    )
    o.write(output / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "prior", "extra", "external", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--steps", type=int, default=150)
    os.umask(0o077)
    run(**vars(p.parse_args()))
