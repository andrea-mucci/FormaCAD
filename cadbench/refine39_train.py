"""Fit residual occupancy and boundary prediction only on reviewed training groups."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import shutil
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F

from . import field37_train, fusion38, fusion38_data, organic16 as o, segment35 as s
from . import refine39 as r, refine39_data as data
from .organic16_mesh import check


def boundary(a):
    return ndi.binary_dilation(a) ^ ndi.binary_erosion(a)


def views(a, key):
    return dict(field37_train.cases((a["points"], a["normals"], a["cameras"]), int(key[:16], 16)))


@lru_cache(maxsize=1)
def parent(path):
    torch.set_num_threads(1)
    return fusion38.load(path)


def sample(job):
    weights, directory, row, output = job
    model = parent(weights)
    key = row["key"]
    check(row["group"] in ("generated_train", "real_train"), "protected example")
    a = data.read(directory, row)
    rng = np.random.default_rng(int(key[:16], 16))
    condition = str(rng.choice(fusion38_data.CONDITIONS))
    obs = views(a, key)[condition]
    base = r.coarse(model, obs)
    ids = r.select(base, obs[0])
    check(len(ids) >= 6144, "insufficient candidate cells")
    ids = rng.choice(ids, 6144, replace=False)
    x = r.features(model, obs, r.interpolate(base), ids)
    truth = a["truth"]
    y = np.column_stack((truth.ravel()[ids], boundary(truth).ravel()[ids]))
    path = output / (key + ".npz")
    with path.open("xb") as f:
        np.savez(f, x=x, y=y)
    print(row["group"], condition, key, flush=True)
    return dict(key=key, condition=condition, sha256=o.digest(path.read_bytes()))


def rows(directories):
    manifests = [s.read(d / "manifest.json") for d in directories]
    check(
        all(
            m["private"] is True and m["weight_release"] == m["redistribution"] == "deny"
            for m in manifests
        ),
        "missing restrictions",
    )
    items = [(d, row) for d, m in zip(directories, manifests, strict=True) for row in m["rows"]]
    data.validate([row for _, row in items])
    indexes = {
        k: sum((m[k] for m in manifests), []) for k in ("training_indexes", "protected_indexes")
    }
    check(
        not set(indexes["training_indexes"]) & set(indexes["protected_indexes"]),
        "overlapping releases",
    )
    return items, indexes


def prepare(weights, dataset, output, workers, reuse=None):
    datasets = [o.digest((d / "manifest.json").read_bytes()) for d in dataset]
    items, indexes = rows(dataset)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    for k in indexes:
        check(set(state[k]) <= set(indexes[k]), "missing parent exclusions")
    for k, g in (("training_meshes", "real_train"), ("test_meshes", "real_test")):
        indexes[k] = [row["key"] for _, row in items if row["group"] == g]
        check(set(state[k]) <= set(indexes[k]), "missing parent identities")
    digest = o.digest(weights.read_bytes())
    jobs = [
        (weights, d, row, output)
        for d, row in items
        if row["group"] in ("real_train", "generated_train")
    ]
    check(jobs, "no training examples")
    output.mkdir(parents=True, mode=0o700)
    previous = {}
    if reuse:
        earlier = s.read(reuse / "samples.json")
        check(
            earlier["weights"] == digest
            and earlier["datasets"] == datasets[: len(earlier["datasets"])],
            "incompatible cached features",
        )
        previous = {row["key"]: row for row in earlier["records"]}
        expected = {row["key"] for _, d, row, _ in jobs if d in dataset[: len(earlier["datasets"])]}
        check(set(previous) == expected, "incomplete sample cache")
        for key, row in previous.items():
            path = reuse / (key + ".npz")
            check(o.digest(path.read_bytes()) == row["sha256"], "changed cached features")
            shutil.copyfile(path, output / path.name)
    with ProcessPoolExecutor(workers) as pool:
        new = list(pool.map(sample, [job for job in jobs if job[2]["key"] not in previous]))
    previous.update({row["key"]: row for row in new})
    records = [previous[job[2]["key"]] for job in jobs]
    check(digest == o.digest(weights.read_bytes()), "changed parent")
    check(
        datasets == [o.digest((d / "manifest.json").read_bytes()) for d in dataset],
        "changed datasets",
    )
    o.write(
        output / "samples.json", dict(**indexes, weights=digest, records=records, datasets=datasets)
    )


def fit(x, y, seed, steps):
    torch.manual_seed(seed)
    head = r.Head()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    losses = []
    for step in range(steps):
        i = torch.randint(len(y), (2048,))
        a, b = head(x[i])
        target, edge = y[i].T
        loss = F.binary_cross_entropy_with_logits(
            a, target, weight=1 + edge
        ) + 0.2 * F.binary_cross_entropy_with_logits(b, edge)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        losses.append(float(loss.detach()))
    return head.eval(), losses


def train(weights, samples, output, seed, steps):
    check(steps > 0, "invalid training length")
    model = parent(weights)
    manifest = s.read(samples / "samples.json")
    check(o.digest(weights.read_bytes()) == manifest["weights"], "changed parent")
    xs, ys = [], []
    for row in manifest["records"]:
        path = samples / (row["key"] + ".npz")
        check(o.digest(path.read_bytes()) == row["sha256"], "changed samples")
        with np.load(path, allow_pickle=False) as f:
            xs.append(f["x"])
            ys.append(f["y"])
    x, y = (torch.from_numpy(np.concatenate(a)).float() for a in (xs, ys))
    head, losses = fit(x, y, seed, steps)
    state = dict(
        schema=r.SCHEMA,
        private=True,
        redistribution="deny",
        weight_release="deny",
        license="CC BY-SA 4.0",
        seed=seed,
        steps=steps,
        parent=model.state_dict(),
        model=head.state_dict(),
        lineage=manifest,
        parameters=sum(p.numel() for p in head.parameters()),
        losses=losses,
    )
    with output.open("xb") as f:
        torch.save(state, f)
    print(
        dict(
            seed=seed,
            examples=len(xs),
            queries=len(y),
            parameters=state["parameters"],
            initial=np.mean(losses[:100]),
            final=np.mean(losses[-100:]),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn in (prepare, train):
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        for name in ("weights", "output"):
            p.add_argument("--" + name, type=Path, required=True)
        if fn == prepare:
            p.add_argument("--dataset", type=Path, action="append", required=True)
            p.add_argument("--reuse", type=Path)
            p.add_argument("--workers", type=int, default=2)
        else:
            p.add_argument("--samples", type=Path, required=True)
            p.add_argument("--seed", type=int, default=3901)
            p.add_argument("--steps", type=int, default=1800)
    os.umask(0o077)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
