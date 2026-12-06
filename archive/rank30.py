"""Measure frequency ranking before geometric refinement on the full sweep test split."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import organic16 as o, sweeps29, tube30
from .organic16_mesh import check, targets


@torch.inference_mode()
def run(weights, count=256):
    check(count > 0, "empty ranking study")
    net = tube30.load(weights)
    hits = np.zeros((2, 2), int)
    errors = []
    for i in range(count):
        r = sweeps29.recipe(i, True)
        obs = targets(sweeps29.mesh(r))[1]
        try:
            q = tube30.frame(obs["points_mm"], obs["normals"])[-1]
        except ValueError:
            continue
        x = tube30.features(q)
        out = net(torch.tensor(x, dtype=torch.float32) * 10)
        label = r["waves"] - 1
        for j, order in enumerate(
            (np.argsort(-x[:, 14]), out[:, 0].argsort(descending=True).numpy())
        ):
            hits[j] += [label == order[0], label in order[:2]]
        # Evaluate the dimension head at the true frequency, independently of ranking.
        predicted = (
            np.array([0.03, 0.5, 0]) + np.array([0.18, 1.1, 0.4]) * out[label, 1:].sigmoid().numpy()
        )
        target = np.array([r["thickness_ratio"], r["aspect"], r["taper"]])
        errors.append([abs(np.array([0.1, 1.0, 0.15]) - target), abs(predicted - target)])
    result = dict(projects=count, frames=len(errors))
    for i, key in enumerate(("geometry", "learned")):
        result[key] = dict(
            top_one=int(hits[i, 0]),
            top_two=int(hits[i, 1]),
            oracle_dimension_mae=np.mean(errors, axis=0)[i].tolist() if errors else None,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tube", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256)
    args = parser.parse_args()
    os.umask(0o077)
    check(not args.output.exists(), "choose a fresh output")
    report = run(args.tube, args.count)
    o.write(args.output, report)
    print(report)
