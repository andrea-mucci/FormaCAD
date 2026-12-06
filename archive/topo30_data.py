"""Cache paired 64³ predictions and 128³ references for topology experiments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import numpy as np
import torch

from . import (
    field26,
    field27,
    field28,
    field28_train,
    generate26,
    grid28,
    observations23,
    organic16,
)
from .organic16_mesh import check, targets


def sample(job):
    split, root, item, weights, path = job
    torch.set_num_threads(1)
    if split in ("train", "synthetic"):
        _, solid, obs = field28_train.shape(item, split == "synthetic")
        project = str(item)
    else:
        if split == "bridge":
            from . import intake30

            project, tri = f"bridge-{item}", intake30.mesh(intake30.recipe(item, True))
        else:
            project, tri = grid28.source(root, item)
        p, n, front, center, span = observations23.frame(targets(tri)[1])
        obs = p, n, front
    model = field28.load(weights)
    base = field27.infer(dict(model=model), obs, 64)["model"]
    prob, _, ids, children, _ = field28.refine(model, obs, base)
    truth = (
        solid(field26.grid(128).reshape(-1, 3)).reshape((128,) * 3)
        if split in ("train", "synthetic")
        else generate26.raster(tri, center, span, 128)
    )
    check(truth.any(), "empty reference")
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, project=project, prob=prob, ids=ids, children=children, truth=truth
        )
    return path.name


def run(split, root, weights, output, workers, count):
    check(
        split in ("train", "synthetic", "real", "bridge") and workers > 0 and count > 0,
        "invalid cache configuration",
    )
    check((split == "real") == bool(root), "provide a root only for real evaluation")
    if root:
        field28.check_release(weights, root)
        items = grid28.cohort(root)
    elif split == "bridge":
        items = range(count)
    elif split == "train":
        items = range(400, 400 + count)
    else:
        items = range(48)
    check(len(items) > 0, "empty cache")
    output.mkdir(parents=True)
    manifest = dict(
        split=split,
        weights=organic16.digest(weights.read_bytes()),
        count=len(items),
        index=organic16.digest((root / "bounded/index.jsonl").read_bytes()) if root else None,
    )
    organic16.write(output / "manifest.json", manifest)
    jobs = [
        (split, root, item, weights, output / f"case-{i:05}.npz") for i, item in enumerate(items)
    ]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name in pool.map(sample, jobs):
            print(name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "synthetic", "real", "bridge"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--count", type=int, default=48)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
