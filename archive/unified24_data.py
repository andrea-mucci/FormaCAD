"""Compose bores and branches independently, keeping a separate asymmetric test family."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from . import topology23_train as old
from .organic16_mesh import check


def composed(rng, family, novel):
    angle = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    phase = rng.uniform(-np.pi, np.pi)
    reverse = rng.random() < 0.3
    power = rng.uniform(1.8, 3.7)
    floor = rng.uniform(0.54, 0.83)
    n = 2 if family == "fork" else 3
    holes = rng.random(n) < 0.75
    holes[rng.integers(n)] = True
    thick = rng.uniform(0.09, 0.115) if n == 3 else rng.uniform(0.135, 0.17)
    radius = rng.uniform(0.32, 0.56)
    start = rng.uniform(0.15, 0.3)
    end = rng.uniform(0.67, 0.85)
    split = rng.uniform(0.15, 0.49)

    def solid(a, b, z):
        z = 1 - z if reverse else z
        x = (a - 0.5) * c + (b - 0.5) * s - 0.025 * np.sin(phase + 5 * z)
        y = -(a - 0.5) * s + (b - 0.5) * c

        def oval(x, y, w, h):
            return (abs(x / w) ** power + abs(y / h) ** power) <= 1

        if family == "handle":
            t = (z - start) / (end - start)
            bow = 0.4 * np.sqrt(np.maximum(0, 1 - (2 * t - 1) ** 2))
            if novel:
                bow = 0.39 * np.minimum(1, np.maximum(0, 4 * np.minimum(t, 1 - t)))
            stem = oval(x + 0.16, y, 0.13, 0.15)
            loop = oval(x + 0.16 - bow, y, 0.095, 0.085) & (t >= 0) & (t <= 1)
            link = oval(x, y, 0.25, 0.09) & ((abs(z - start) < 0.04) | (abs(z - end) < 0.04))
            hole = oval(x + 0.16, y, 0.13 * radius, 0.15 * radius)
            if novel:
                hole = hole & (z > floor)
            return (stem | loop | link) & ~hole
        spread = 0.29 * np.clip((z - split) / 0.42, 0, 1)
        mask = False
        cut = False
        for i, k in enumerate(np.linspace(-1, 1, n)):
            dx = x - k * spread
            dy = y - (0.09 * k * spread / 0.29 if novel else 0)
            mask = mask | oval(dx, dy, thick, 0.13)
            if holes[i]:
                level = floor if not novel else 0.52 + 0.14 * i
                cut = cut | ((z > level) & oval(dx, dy, radius * thick, radius * 0.13))
        return mask & ~cut

    return solid


def sample(job):
    split, i = job
    if split in ("train", "test", "shift"):
        return old.example(i, split)
    check(split in ("mixed", "novel"), "unknown split")
    family = ("fork", "handle", "prongs")[i % 3]
    rng = np.random.default_rng([24, int(split == "novel"), i])
    u = (np.arange(62) + 0.5) / 62
    for _ in range(64):
        solid = composed(rng, family, split == "novel")
        v = solid(u[:, None, None], u[None, :, None], u[None, None, :])
        if ndi.label(v)[1] == 1:
            return old.render(solid, v, rng, family)
    raise ValueError("disconnected composition")


def prepare(output, workers=2):
    output.mkdir(parents=True)
    seen = set()
    with ProcessPoolExecutor(workers) as pool:
        for split, n in [
            ("train", 400),
            ("mixed", 420),
            ("test", 150),
            ("shift", 150),
            ("novel", 150),
        ]:
            rows = list(pool.map(sample, [(split, i) for i in range(n)], chunksize=5))
            x, y, f, keys = zip(*rows, strict=True)
            check(not seen.intersection(keys) and len(set(keys)) == n, "duplicate occupancy")
            seen.update(keys)
            torch.save((torch.tensor(np.stack(x)), torch.tensor(y), f), output / (split + ".pt"))
            print(split, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    os.umask(0o077)
    prepare(**vars(p.parse_args()))
