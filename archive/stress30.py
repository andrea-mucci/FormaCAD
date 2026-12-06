"""Evaluate noisy tube reconstruction and rejection of out-of-family bridges."""

import argparse
import os
from pathlib import Path

import numpy as np

from . import benchmark30, generate30, intake30, loft19_eval, organic16 as o, sweeps29, tube30
from .organic16_mesh import check, targets


def run(weights, output, count=12):
    check(count > 0, "empty study")
    net = tube30.load(weights)
    output.mkdir(parents=True)
    summary = {}
    for kind in ("noisy", "bridge"):
        rows = []
        for i in range(count):
            if kind == "bridge":
                tri = intake30.mesh(intake30.recipe(i, True))
                tunnels = 4 + i % 2
            else:
                r = sweeps29.recipe(192 + i, True)
                tri = sweeps29.mesh(r)
                tunnels = int(r["angle_deg"] == 360)
            obs = targets(tri)[1]
            if kind == "noisy":
                rng = np.random.default_rng([30, i])
                p, n = obs["points_mm"], obs["normals"]
                p += rng.normal(size=p.shape) * np.ptp(p, axis=0).max() * 0.001
                n += rng.normal(size=n.shape) * 0.04
                n /= np.linalg.norm(n, axis=1, keepdims=True)
            folder = output / f"{kind}-{i:03}"
            folder.mkdir()
            report, mesh = generate30.recover(obs, net, folder)
            score = None
            if mesh is not None:
                score = dict(
                    iou=loft19_eval.compare(tri, {"tube": mesh}, 96)["tube"]["iou"],
                    correct=int(report["tunnels"] == tunnels),
                )
            o.write(folder / "decision.json", dict(**report, score=score))
            rows.append(score)
        summary[kind] = benchmark30.summary(rows)
    o.write(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tube", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    os.umask(0o077)
    print(run(args.tube, args.output, args.count))
