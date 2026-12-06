"""Replay registration and compare direct opening counts on the held-out captures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import view38_data as data
from .organic16_mesh import check


def replay(root, workers):
    test = data.read(root)["test"]
    hits = 0
    with ProcessPoolExecutor(workers) as pool:
        for (a, r), (b, _), (x, y, recipe, _) in zip(
            test["initial"], test["extra"], pool.map(data.pair, data.ids("test")), strict=True
        ):
            check(r == recipe and np.array_equal(a, x) and np.array_equal(b, y), "changed capture")
            hits += data.counts(y) == (r["channels"], r["through"])
    return dict(exact=hits, designs=len(test["extra"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    print(replay(**vars(p.parse_args())))
