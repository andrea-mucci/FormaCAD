"""Matched organic occupancy transfer study with disjoint wave counts."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from . import adapt26, adapt28, field26, field27, field27_train, field28, field28_train, field29
from . import generate26, observations23, organic16 as o, sweeps29
from .organic16_mesh import check, targets


def example(i, test, side):
    recipe = sweeps29.recipe(i, test)
    tri = sweeps29.mesh(recipe)
    p, n, front, c, s = observations23.frame(targets(tri)[1])
    return (p, n, front), generate26.raster(tri, c, s, side), int(recipe["angle_deg"] == 360)


def train(weights, output, count):
    check(2 <= count <= 1200, "expected 2 to 1200 training shapes")
    parent = field27_train.synthetic(weights, field28.SCHEMA)
    output.mkdir(parents=True)
    replay = [field28_train.sample(i) for i in range(32)]
    check([key for _, _, key in replay] == parent["training"][:32], "changed synthetic replay")
    old = adapt26.tensors([(x, y, np.ones(len(y), bool)) for x, y, _ in replay])
    rows = []
    allowed = 0
    for i in range(count):
        # Alternate resolution within each topology class.
        obs, y, g = example(i, False, 64 if i % 4 < 2 else 128)
        row, audit = adapt28.patches(obs, y, np.random.default_rng([2908, i]), g)
        rows.append(row)
        allowed += int(audit["topology_loss_enabled"])
        if i % 16 == 15:
            print("sampled", i + 1, flush=True)
    model = adapt28.fit(field28.load(weights), adapt26.tensors(rows), old, groups=count)
    meta = dict(
        parent=adapt26.digest(weights), sweeps=count, replay=32, steps=150, topology_enabled=allowed
    )
    torch.save(dict(schema=field28.SCHEMA, model=model.state_dict(), **meta), output / "model.pt")
    o.write(output / "training.json", meta)


def measure(models, obs, truth):
    result = {}
    band = ndi.binary_dilation(truth) ^ ndi.binary_erosion(truth)
    for key, v in field27.infer(models, obs, 64).items():
        mask = field28.regularize(v) >= 0.5
        result[key] = dict(
            **field27_train.metrics(mask, truth, band),
            topology_exact=int(field29.signature(mask) == field29.signature(truth)),
        )
    return result


def evaluate(weights, output, count):
    check(count > 0, "empty evaluation")
    state = field27_train.synthetic(output / "model.pt", field28.SCHEMA)
    check(state["parent"] == adapt26.digest(weights), "changed parent")
    models = dict(parent=field28.load(weights), adapted=field28.load(output / "model.pt"))
    report = {k: state[k] for k in ("sweeps", "replay", "steps", "topology_enabled")}
    report["per_group"] = count
    output = output / f"evaluation-{count}"
    output.mkdir(exist_ok=False)
    for group in ("waves_4_5", "familiar"):
        rows = []
        for i in range(count):
            if group == "familiar":
                _, solid, obs = field28_train.shape(i, True)
                truth = solid(field26.grid(64).reshape(-1, 3)).reshape((64,) * 3)
            else:
                obs, truth, _ = example(i, True, 64)
            row = measure(models, obs, truth)
            rows.append(row)
            o.write(output / f"{group}-{i:04}.json", row)
        report[group] = {
            k: {m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][k]} for k in models
        }
    o.write(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate"])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    training = args.mode == "train"
    (train if training else evaluate)(
        args.weights,
        args.output,
        args.count if args.count is not None else (96 if training else 24),
    )
