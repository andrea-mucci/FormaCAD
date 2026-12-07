"""Train on uniform and boundary cells, then compare both fields on one fine lattice."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

import formacad.models.section_field as section_field_module
import formacad.models.train_section_field as train_section_field_module
import formacad.models.spatial_field as spatial_field_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check


def thin(rng):
    wall = rng.uniform(0.018, 0.055)
    bottom = rng.uniform(0.025, 0.11)
    twist = rng.uniform(-4, 4)
    lobes = int(rng.integers(2, 9))
    lean = rng.uniform(-0.14, 0.14)
    radius = rng.uniform(0.32, 0.39)
    wave = rng.uniform(0.01, 0.055)
    axis = rng.permutation(3)

    def solid(q):
        x, y, z = (q[:, axis] - 0.5).T
        r = np.hypot(x - lean * z, y)
        edge = radius + wave * np.cos(lobes * np.arctan2(y, x - lean * z) + twist * z)
        return (abs(z) <= 0.5) & (r < edge) & ((r >= edge - wall) | (z < bottom - 0.5))

    return solid


def design(i, test):
    rng = np.random.default_rng([27, int(test), i])
    solid = thin(rng) if i % 3 == 2 else train_section_field_module.geometry(rng, i % 3)
    obs = train_section_field_module.sensors(solid, rng, 1024 if test else 2048)
    q = section_field_module.grid(64)
    y = solid(q.reshape(-1, 3)).reshape((64,) * 3)
    key = hashlib.sha256(np.packbits(y).tobytes()).hexdigest()
    band = ndi.binary_dilation(y) ^ ndi.binary_erosion(y)
    return rng, obs, q, y, key, band


def sample(i):
    rng, obs, q, y, key, band = design(i, False)
    idx = np.r_[rng.choice(y.size, 4096, replace=False), rng.choice(np.flatnonzero(band), 2048)]
    return spatial_field_module.evidence(*obs, q.reshape(-1, 3)[idx]), y.ravel()[idx], key


def fit(x, y, steps=1800):
    torch.manual_seed(2701)
    model = spatial_field_module.Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00025)
    for _ in range(steps):
        idx = torch.randint(len(y), (1536,))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[idx]).flatten(), y[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    return model.eval()


def train(output, pool):
    output.mkdir(parents=True)
    rows = []
    for i, row in enumerate(pool.map(sample, range(192), chunksize=4)):
        rows.append(row)
        if i % 16 == 0:
            print("train", i, flush=True)
    xs, ys, keys = zip(*rows, strict=True)
    check(len(set(keys)) == len(keys), "duplicate training geometry")
    model = fit(torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)).float())
    torch.save(
        dict(schema=spatial_field_module.SCHEMA, model=model.state_dict(), training=list(keys)),
        output / "model.pt",
    )
    print("checkpoint ready", flush=True)


def sections(mask):
    # Four-connected material, eight-connected air. The padded exterior is
    # always a single background component and must not count as an opening.
    return np.asarray(
        [
            (ndi.label(layer)[1], ndi.label(~np.pad(layer, 1), np.ones((3, 3)))[1] - 1)
            for layer in mask
        ]
    )


def metrics(pred, y, band):
    a, b = sections(pred), sections(y)
    return dict(
        section_pairs_exact=float(np.mean((a == b).all(1))),
        section_holes_exact=float(np.mean(a[:, 1] == b[:, 1])),
        section_hole_count_mae=float(np.mean(np.abs(a[:, 1] - b[:, 1]))),
        iou=float((pred & y).sum() / (pred | y).sum()),
        boundary_error=float((pred != y)[band].mean()),
        components_exact=int(ndi.label(pred)[1] == ndi.label(y)[1]),
    )


@torch.inference_mode()
def reference26(model, obs, grid):
    queries = grid.reshape(-1, 3)
    pred = []
    for j in range(0, len(queries), spatial_field_module.CHUNK):
        sub = queries[j : j + spatial_field_module.CHUNK]
        x = torch.from_numpy(section_field_module.evidence(*obs, sub))
        pred.append(model(x).flatten().numpy() >= 0)
    return np.concatenate(pred).reshape(grid.shape[:-1])


@torch.inference_mode()
def score(job):
    i, parent, weights = job
    _, obs, q, y, key, band = design(i, True)
    models = [section_field_module.load(parent), spatial_field_module.load(weights)]
    scores = {}
    for side in [32, 64]:
        grid = q if side == 64 else section_field_module.grid(side)
        baseline = reference26(models[0], obs, grid)
        current = spatial_field_module.infer({"m": models[1]}, obs, side)["m"] >= 0.5
        for name, v in [("gen26", baseline), ("gen27", current)]:
            if side == 32:
                v = v.repeat(2, 0).repeat(2, 1).repeat(2, 2)
            scores[f"{name}_{side}"] = metrics(v, y, band)
    return key, scores


def synthetic(path, schema):
    state = torch.load(path, weights_only=True, map_location="cpu")
    check(
        state.get("schema") == schema and not state.get("private"), "expected synthetic checkpoint"
    )
    return state


def run(output, parent, workers, evaluate_only=None):
    synthetic(parent, section_field_module.SCHEMA)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        if evaluate_only is None:
            train(output, pool)
            weights = output / "model.pt"
        else:
            output.mkdir(parents=True)
            weights = evaluate_only
        seen = set(synthetic(weights, spatial_field_module.SCHEMA).get("training", []))
        check(len(seen) == 192, "expected 192 unique training grids")
        rows = []
        for key, row in pool.map(score, [(i, parent, weights) for i in range(48)]):
            check(key not in seen, "duplicate held-out geometry")
            seen.add(key)
            rows.append(row)
            print("test", len(rows), flush=True)
    means = {}
    for name, subset in [
        ("all", rows),
        ("bores", rows[::3]),
        ("vessels", rows[1::3]),
        ("thin", rows[2::3]),
    ]:
        means[name] = {
            k: {metric: float(np.mean([r[k][metric] for r in subset])) for metric in rows[0][k]}
            for k in rows[0]
        }
    sources_module.write(
        output / "summary.json",
        dict(
            train=192,
            test=48,
            seed=2701,
            steps=1800,
            parameters=sum(p.numel() for p in spatial_field_module.load(weights).parameters()),
            mean=means,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--evaluate-only", type=Path, help="Replay a synthetic Gen-27 checkpoint without fitting"
    )
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "field26": "section_field_module",
        "old": "train_section_field_module",
        "field27": "spatial_field_module",
        "o": "sources_module",
    },
)
