"""Independent triangulated ribbon fixtures with a varying path, shear and thickness."""

import argparse
import os
from pathlib import Path

import numpy as np

from . import benchmark31, generate31, organic16 as o
from .organic16_mesh import targets, check


def fixture(i):
    rng = np.random.default_rng(31000 + i)
    t = np.linspace(0, 1, 101)
    a = 2 * np.pi * (rng.uniform(0.65, 1.35) * t + rng.uniform())
    x = 100 * t - 50
    y = rng.uniform(7, 17) * np.sin(a)
    z = 12 + 4 * np.cos(a / 2)
    height = 2 * z
    width = rng.uniform(5, 10) * (1 + 0.18 * np.sin(a))
    shear = rng.uniform(1, 6) * np.cos(a)
    rings = np.stack(
        [
            np.column_stack([x, y + (u * width + v * shear) / 2, z + v * height / 2])
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ],
        axis=1,
    )
    quads = [rings[0, ::-1], rings[-1]]
    for left, right in zip(rings[:-1], rings[1:], strict=True):
        for j in range(4):
            k = (j + 1) % 4
            quads.append([left[j], left[k], right[k], right[j]])
    tri = np.asarray(quads)[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
    return np.roll(tri, i % 3, axis=2) + rng.uniform(-30, 30, 3)


def run(output, count):
    check(1 <= count <= 512, "invalid count")
    output.mkdir(parents=True)
    scores = []
    for i in range(count):
        tri = fixture(i)
        obs = targets(tri)[1]
        folder = output / f"case-{i:03}"
        folder.mkdir()
        report, mesh = generate31.recover(obs, folder)
        o.write(folder / "decision.json", report)
        if mesh is not None:
            benchmark31.edit(folder)
            scores.append(benchmark31.score(tri, mesh, report))
    total = sum(s["iou"] for s in scores)
    result = dict(
        projects=count,
        returned=len(scores),
        same_genus=sum(s["same_genus"] for s in scores),
        mean_all=total / count,
        mean_returned=total / len(scores) if scores else None,
    )
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
