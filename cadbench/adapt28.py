"""Private mixed-resolution adaptation with topology supervision gated by label quality."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F

from . import (
    adapt26,
    adapt27,
    benchmark23,
    field27,
    field27_train as old,
    field28,
    field28_train as train,
)
from . import generate26, intake24, learn18_data, observations23, organic16 as o
from .organic16_mesh import check, inspect, targets


def patches(obs, y, rng, genus):
    side = len(y)
    check(y.any(), "empty registered occupancy")
    audit = adapt27.label_audit(y, genus)
    reliable = (
        audit["components"] == 1
        and audit["filled_cells"] == 0
        and audit["dominant_tunnels"] == genus
    )
    audit["topology_loss_enabled"] = reliable
    band = ndi.binary_dilation(y) ^ ndi.binary_erosion(y)
    ids = np.r_[rng.choice(np.flatnonzero(band), 168), rng.integers(y.size, size=72)]
    center = np.column_stack(np.unravel_index(ids, y.shape)).clip(1, side - 2)
    zxy = center[:, None] + np.indices((3,) * 3).reshape(3, -1).T - 1
    truth = y[tuple(zxy.transpose(2, 0, 1))]
    xyz = (zxy.reshape(-1, 3)[:, [1, 2, 0]] + 0.5) / side
    x = field27.evidence(*obs, xyz).reshape(-1, 27, field27.WIDTH)
    return (x, truth, np.full(len(x), reliable)), audit


def balanced_indices(groups, width, n, generator):
    """Shuffle complete passes through mesh-resolution pairs, then choose a patch."""
    order = torch.cat(
        [torch.randperm(groups, generator=generator) for _ in range((n + groups - 1) // groups)]
    )[:n]
    return width * order + torch.randint(width, (n,), generator=generator)


def fit(model, real, replay, steps=150, groups=1):
    gen = torch.Generator().manual_seed(2803)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0002)
    model.train()
    check(
        len(real[0]) % groups == 0 and groups <= steps * 16,
        "need equal patches per group and at least one update sample per group",
    )
    order = balanced_indices(groups, len(real[0]) // groups, steps * 16, gen).reshape(steps, 16)
    for selected in order:
        batches = []
        for data, idx in [
            (real, selected),
            (replay, torch.randint(len(replay[0]), (48,), generator=gen)),
        ]:
            batches.append(tuple(x[idx] for x in data))
        x, y, gate = map(torch.cat, zip(*batches, strict=True))
        logits = model(x).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y) + 0.24 * train.topology(
            logits[gate.bool()].sigmoid(), y[gate.bool()]
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def sample(job):
    release, row = job
    check(
        row["rights"]["local_training"] == "allow"
        and row["split"] == "train"
        and row["intended_use"] == "training",
        "expected reviewed training assets",
    )
    tri = learn18_data.triangles(release, row)
    mesh = inspect(tri)[0]
    fp = mesh["normalized_sha256"]
    rng = np.random.default_rng([2802, int(fp[:16], 16)])
    genus = 1 - (mesh["vertices"] - len(tri) // 2) // 2
    p, n, front, c, s = observations23.frame(targets(tri)[1])
    audit = {}
    real = []
    for side in (64, 128):
        y = generate26.raster(tri, c, s, side)
        data, audit[str(side)] = patches((p, n, front), y, rng, genus)
        real.append(data)
    return fp, real, audit


def adapt(weights, batch, protected, output, workers=1):
    check(not output.exists(), "choose fresh output")
    parent = old.synthetic(weights, field28.SCHEMA)
    check(parent.get("topology_weight") == 0.24, "start from primary topology checkpoint")
    intake24.load(batch, protected)
    release = batch / "release"
    inventory = o.inventory(release / "inventory.jsonl")
    real = []
    audits = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [(release, row) for row in inventory.values()]
        for fp, data, audit in pool.map(sample, jobs):
            check(fp not in audits, "duplicate training geometry")
            audits[fp] = audit
            real.extend(data)
            print("sampled", len(audits), flush=True)
        check(real, "empty training set")
        rows = list(pool.map(train.sample, range(32)))
    check([r[2] for r in rows] == parent["training"][:32], "changed replay")
    replay = [(x, y, np.ones(len(y), bool)) for x, y, _ in rows]
    steps = max(150, (len(real) + 15) // 16)
    model = fit(
        field28.load(weights),
        adapt26.tensors(real),
        adapt26.tensors(replay),
        groups=len(real),
        steps=steps,
    )
    meta = dict(
        private=True,
        parent=adapt26.digest(weights),
        batch=adapt26.digest(batch / "train/manifest.json"),
        protected_indexes=sorted({adapt26.digest(r / "index.jsonl") for r in protected}),
        training_meshes=sorted(audits),
        meshes=len(audits),
        label_audits=audits,
        steps=steps,
        cell_seed=2802,
        update_seed=2803,
        replayed_designs=32,
    )
    output.mkdir(parents=True)
    torch.save(dict(schema=field28.SCHEMA, model=model.state_dict(), **meta), output / "model.pt")
    o.write(output / "manifest.json", meta)


def score_one(job):
    from . import grid28

    weights, adapted, root, row, fp = job
    torch.set_num_threads(1)
    models = {"primary": field28.load(weights), "adapted": field28.load(adapted)}
    tri = learn18_data.triangles(root, row)
    check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
    p, n, front, c, s = observations23.frame(targets(tri)[1])
    obs = p, n, front
    grids = field27.infer(models, obs, 64)
    preds = {name: field28.refine(model, obs, grids[name]) for name, model in models.items()}
    scores = {}
    for side in (64, 128):
        y = generate26.raster(tri, c, s, side)
        check(y.any(), "empty evaluation reference")
        band = ndi.binary_dilation(y) ^ ndi.binary_erosion(y)
        for name, (prob, _, ids, children, _) in preds.items():
            if side == 128:
                prob = grid28.materialize(prob, ids, children)
                name += "_sparse128"
            scores[name] = old.metrics(prob >= 0.5, y, band)
    return scores


def evaluate(weights, adapted, root, output, workers=1):
    check(not output.exists(), "choose fresh output")
    field28.check_release(adapted, root)
    state = torch.load(adapted, map_location="cpu", weights_only=True)
    check(
        state.get("private") and state.get("parent") == adapt26.digest(weights),
        "wrong checkpoint pair",
    )
    items = benchmark23.release(root, per_project=True)
    check(
        items and not set(state["training_meshes"]).intersection(fp for _, fp in items),
        "empty or overlapping evaluation",
    )
    rows = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [(weights, adapted, root, row, fp) for row, fp in items]
        for scores in pool.map(score_one, jobs):
            rows.append(scores)
            print("evaluated", len(rows), len(items), flush=True)
    means = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][k]} for k in rows[0]}
    o.write(
        output,
        dict(
            projects=len(rows),
            mean_metrics=means,
            project_metrics=rows,
            mean_grid_iou={k: v["iou"] for k, v in means.items()},
            index=adapt26.digest(root / "bounded/index.jsonl"),
            parent=adapt26.digest(weights),
            adapted=adapt26.digest(adapted),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    fit_parser = sub.add_parser("train")
    score = sub.add_parser("evaluate")
    for p in [fit_parser, score]:
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--weights", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    fit_parser.add_argument("--batch", type=Path, required=True)
    fit_parser.add_argument("--protected", type=Path, nargs="+", required=True)
    fit_parser.set_defaults(action=adapt)
    score.add_argument("--adapted", type=Path, required=True)
    score.add_argument("--root", type=Path, required=True)
    score.set_defaults(action=evaluate)
    os.umask(0o077)
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    args.pop("action")(**args)
