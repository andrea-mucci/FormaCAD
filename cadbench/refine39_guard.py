"""Optional review experiment preserving the interpolated grid's topology counts."""

import argparse
from itertools import combinations, product
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import organic37_capture, refine39
from .intake38 import betti
from .organic16_mesh import check


def incident(dimension):
    """Neighbor offsets required to complete each incident edge, face or cube."""
    cells = []
    for axes in combinations(range(3), dimension):
        for signs in product((-1, 1), repeat=dimension):
            steps = np.eye(3, dtype=int)[list(axes)] * np.asarray(signs)[:, None]
            cells.append(
                [sum(subset) for k in range(1, dimension + 1) for subset in combinations(steps, k)]
            )
    return np.asarray(cells) + 1


CELLS = [incident(k) for k in (1, 2, 3)]


def connected(shell, material):
    # Separate independent 3³ neighborhoods with empty planes, then label once.
    blocks = np.pad(shell, ((0, 0), (0, 1), (0, 0), (0, 0))).reshape(-1, 3, 3)
    labels = ndi.label(blocks, ndi.generate_binary_structure(3, 1 if material else 3))[0]
    labels = labels.reshape(-1, 4, 3, 3)[:, :3]
    touching = ndi.generate_binary_structure(3, 1 if material else 3)
    ids = labels[:, touching]
    return (ids.max(1) > 0) & (ids.max(1) == np.where(ids > 0, ids, labels.size + 1).min(1))


def simple(patches):
    """Allow a flip only if connectivity and incident Euler contribution are unchanged."""
    fg = patches.copy()
    bg = ~patches
    fg[:, 1, 1, 1] = False
    bg[:, 1, 1, 1] = False
    keep = connected(fg, True) & connected(bg, False)
    delta = np.ones(len(fg), dtype=int)
    for sign, offsets in zip((-1, 1, -1), CELLS, strict=True):
        cells = fg[(slice(None), *np.moveaxis(offsets, -1, 0))]
        delta += sign * cells.all(2).sum(1)
    return keep & (delta == 0)


def guard(linear, adaptive):
    for p in (linear, adaptive):
        check(
            p.shape == (64,) * 3 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
            "expected 64³ probabilities",
        )
    initial = linear >= 0.5
    target = adaptive >= 0.5
    padded = np.pad(initial, 1)
    current = padded[1:-1, 1:-1, 1:-1]
    patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3, 3))
    delta = np.argwhere(initial != target)
    colors = (delta % 3) @ np.array([9, 3, 1])
    groups = [delta[colors == i] for i in range(27)]
    # Same-color centers have disjoint neighborhoods, so these flips commute.
    for _ in range(3):
        changed = 0
        for group in groups:
            idx = tuple(group.T)
            pending = group[current[idx] != target[idx]]
            if not len(pending):
                continue
            allow = simple(patches[tuple(pending.T)])
            idx = tuple(pending[allow].T)
            current[idx] = target[idx]
            changed += int(allow.sum())
        if not changed:
            break
    check(betti(current) == betti(initial), "topology count verification failed")
    return np.where(current == target, adaptive, linear)


def export(linear, adaptive, output):
    a, c, s, m = organic37_capture.archive(linear)
    b, d, t, n = organic37_capture.archive(adaptive)
    check(
        np.array_equal(c, d)
        and np.array_equal(s, t)
        and m["weights"] == n["weights"]
        and m["available_xyz"] == n["available_xyz"],
        "incompatible fields",
    )
    refine39.archive(output, guard(a, b), c, s, m["available_xyz"], m["weights"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("linear", "adaptive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    os.umask(0o077)
    export(**vars(parser.parse_args()))
