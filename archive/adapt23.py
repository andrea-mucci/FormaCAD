"""Private supervised topology adaptation with synthetic rehearsal and a fixed endpoint."""

import argparse
import io
import os
from pathlib import Path

import numpy as np
import torch

from . import (
    adapt22,
    benchmark23,
    intake22,
    intake23,
    learn18_data,
    observations23,
    organic16 as o,
    thingi_source,
    topology23 as t,
    topology23_train as train,
)
from .organic16_mesh import check, targets


def fit(model, real, replay, steps=80):
    rng = torch.Generator().manual_seed(2304)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0001)
    model.train()
    for _ in range(steps):
        batches = []
        for x, y in (real, replay):
            i = torch.randint(len(y), (16,), generator=rng)
            batches.append((x[i], y[i]))
        x, y = map(torch.cat, zip(*batches, strict=True))
        logits = model(x, torch.ones(len(y), 2, dtype=torch.bool))
        labels = torch.stack((y // 4, y % 4), -1)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), labels.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def training(items, protected, signatures):
    adapt22.separated([r for _, r in items], [r for r, _ in protected])
    blocked = set()
    for row, fp in protected:
        blocked.update(intake22.tags(row, fp) | intake22.identities(row))
    features, labels, seen = [], [], set()
    for root, row in items:
        tri = learn18_data.triangles(root, row)
        meta, arrays = targets(tri)
        fp = meta["normalized_sha256"]
        check(
            fp not in seen
            and not intake22.near(intake22.describe(arrays["points_mm"]), signatures)
            and not blocked.intersection(intake22.tags(row, fp) | intake22.identities(row)),
            "duplicate training mesh or protected identity",
        )
        seen.add(fp)
        labels.extend([[4 * a + b for a, b in t.reference(tri)]] * 2)
        features.extend([t.observe(tri), observations23.features(arrays)])
    return torch.tensor(np.stack(features)), torch.tensor(labels)


def run(weights, prior, extra, external, output):
    index = o.digest((external / "bounded/index.jsonl").read_bytes())
    check(
        index in intake23.verified(extra)["protected_indexes"], "missing protected evaluation index"
    )
    items = adapt22.screened(prior, thingi_source.load) + adapt22.screened(extra, intake22.load)
    protected = benchmark23.release(external)
    signatures = []
    for _, raw in intake22.transfer18.records([external / "bounded"]):
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            signatures.append(intake22.describe(z["points_mm"]))
    check(len(signatures) == len(protected), "incomplete evaluation exclusions")
    real = training(items, protected, signatures)
    x, y, _ = train.data("train", 80, set())
    model = fit(t.load(weights), real, (x, y))
    output.mkdir(parents=True)
    source = t.checkpoint(weights)
    torch.save(
        dict(schema=t.SCHEMA, model=model.state_dict(), modal=source["modal"], private=True),
        output / "model.pt",
    )
    o.write(
        output / "manifest.json",
        dict(
            project_assets=len(items),
            steps=80,
            protected=index,
            parent=o.digest(weights.read_bytes()),
            training_manifests=[
                o.digest((root / "train/manifest.json").read_bytes()) for root in (prior, extra)
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "prior", "extra", "external", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
