"""New synthetic geometry for reliability learning, with a separate sensor stress test."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

import formacad.inspect.topology as topology_module
from formacad.data.mesh_io import check


def shape(rng):
    # Rounded rectangular body, angled longitudinal bores and optional side windows.
    power = rng.uniform(1.7, 9)
    slope = rng.uniform(-0.15, 0.15)
    taper = rng.uniform(-0.2, 0.2)
    n = int(rng.integers(4))
    holes = [
        (
            x,
            rng.uniform(-0.12, 0.12),
            rng.uniform(0.045, 0.1),
            rng.choice([-0.6, rng.uniform(-0.4, 0.35)]),
        )
        for x in np.linspace(-0.22, 0.22, n)
        if n
    ]
    side = rng.random() < 0.6
    radius = rng.uniform(0.07, 0.26)
    offset = rng.uniform(-0.18, 0.18)
    angle = rng.uniform(-1.5, 1.5)
    c, s = np.cos(angle), np.sin(angle)

    def field(x, y, z):
        x, y = c * x + s * y, -s * x + c * y
        x = x - z * slope
        body = (abs(x / (0.37 + taper * z)) ** power + abs(y / 0.31) ** power <= 1) & (
            abs(z) <= 0.43
        )
        for a, b, r, h in holes:
            body = body & ~(((x - a) ** 2 + (y - b) ** 2 < r * r) & (z > h))
        if side:
            body = body & ~((x - offset) ** 2 + z * z < radius * radius)
        return body

    return field


def observe(v, rng, n):
    side = len(v)
    pad = np.pad(v, 1)
    exposed = []
    for axis in range(3):
        for sign in (-1, 1):
            ijk = np.argwhere(v & ~np.roll(pad, -sign, axis)[1:-1, 1:-1, 1:-1])
            exposed.append(np.column_stack((ijk, np.full(len(ijk), axis), np.full(len(ijk), sign))))
    faces = np.concatenate(exposed)
    chosen = faces[rng.integers(len(faces), size=n)]
    offset = rng.random((n, 3))
    offset[np.arange(n), chosen[:, 3]] = (chosen[:, 4] + 1) / 2
    p = (chosen[:, :3] + offset) / side
    normal = -np.stack(np.gradient(ndi.gaussian_filter(pad.astype(float), 0.8)), -1)
    normals = normal[tuple((chosen[:, :3] + 1).T)]
    front = [
        np.where(
            v,
            ((np.arange(side) + 1) / side).reshape([side if i == a else 1 for i in range(3)]),
            -np.inf,
        ).max(a)
        for a in range(3)
    ]
    return topology_module.features(p, normals, front)


def sample(index, test=False):
    rng = np.random.default_rng([25, int(test), index])
    axis = rng.permutation(3)
    signs = rng.choice([-1, 1], 3)
    for _ in range(32):
        f = shape(rng)

        def orient(x, y, z):
            a = (x, y, z)
            return f(*(a[j] * signs[j] for j in axis))

        u = (np.arange(62) + 0.5) / 62
        rough = orient(u[:, None, None] - 0.5, u[None, :, None] - 0.5, u[None, None, :] - 0.5)
        lo, hi = (
            np.array([(s.start, s.stop) for s in ndi.find_objects(rough, max_label=1)[0]]).T / 62
            - 0.5
        )

        def solid(x, y, z):
            return orient(*(a + b * (c - a) for a, b, c in zip(lo, (x, y, z), hi, strict=True)))

        v = solid(u[:, None, None], u[None, :, None], u[None, None, :])
        if ndi.label(v)[1] == 1:
            break
    else:
        raise ValueError("disconnected grid")
    grid = (np.arange(128) + 0.5) / 128
    y = [
        4 * a + b
        for a, b in map(
            topology_module.counts,
            solid(grid[None, :, None], grid[None, None, :], topology_module.HEIGHTS[:, None, None]),
        )
    ]
    n = 1024 if test else int(rng.choice([1536, 2048, 4096, 8192]))
    return observe(v, rng, n), y, hashlib.sha256(v.tobytes()).hexdigest()


def prepare(output):
    output.mkdir(parents=True)
    seen = set()
    for split, n in [("extra", 360), ("stress", 100)]:
        rows = []
        for i in range(n):
            x, y, key = sample(i, split == "stress")
            check(key not in seen, "duplicate grid")
            seen.add(key)
            rows.append((x, y))
            if (i + 1) % 50 == 0:
                print(split, i + 1, flush=True)
        x, y = zip(*rows, strict=True)
        torch.save((torch.tensor(np.stack(x)), torch.tensor(y)), output / (split + ".pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    prepare(p.parse_args().output)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"top": "topology_module"})
