"""Paired synthetic occupancy ablations on the established Gen-27 test shapes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
import os
from pathlib import Path

import numpy as np
import torch

from . import field27, field27_train as old, field28, field28_train as train, organic16
from .organic16_mesh import check


def score(job):
    i, parent, folder = job
    _, obs, _, y, key, band = old.design(i, True)
    _, solid, _ = train.shape(i, True)
    models = dict(
        gen27=field27.load(parent),
        control=field28.load(folder / "control.pt"),
        topology=field28.load(folder / "model.pt"),
    )
    grids = field27.infer(models, obs, 64)
    scores = {k: old.metrics(v >= 0.5, y, band) for k, v in grids.items()}
    details = {}
    for name in ("control", "topology"):
        base = grids[name]
        final, info, ids, fine, fused = field28.refine(models[name], obs, base)
        for suffix, grid in [
            ("smooth", field28.regularize(base)),
            ("local", fused),
            ("full", final),
        ]:
            scores[name + "_" + suffix] = old.metrics(grid >= 0.5, y, band)
        truth = solid(field28.child_xyz(ids)).reshape(fine.shape)
        repeated = base.ravel()[ids, None, None, None] >= 0.5
        details[name] = dict(
            **info,
            repeated_child_error=float((repeated != truth).mean()),
            native_child_error=float(((fine >= 0.5) != truth).mean()),
        )
    return key, scores, details


def means(rows):
    return {k: {m: float(np.mean([r[k][m] for r in rows])) for m in rows[0][k]} for k in rows[0]}


def run(parent, folder, workers, output):
    check(not output.exists(), "choose fresh output")
    keys = old.synthetic(parent, field27.SCHEMA)["training"]
    seen = set(keys)
    check(len(seen) == 192, "expected 192 training shapes")
    for name, weight in [("model", 0.24), ("control", 0.0)]:
        state = old.synthetic(folder / (name + ".pt"), field28.SCHEMA)
        check(
            state["training"] == keys
            and state["parent"] == hashlib.sha256(parent.read_bytes()).hexdigest()
            and state["topology_weight"] == weight,
            "wrong paired checkpoint",
        )
    rows = []
    details = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for key, scores, info in pool.map(score, [(i, parent, folder) for i in range(48)]):
            check(key not in seen, "repeated test geometry")
            seen.add(key)
            rows.append(scores)
            details.append(info)
            print("test", len(rows), flush=True)
    organic16.write(
        output,
        dict(
            train=192,
            test=48,
            seed=2801,
            steps=train.STEPS,
            parameters=sum(p.numel() for p in field28.load(folder / "model.pt").parameters()),
            mean={
                k: means(v)
                for k, v in [
                    ("all", rows),
                    ("bores", rows[::3]),
                    ("vessels", rows[1::3]),
                    ("thin", rows[2::3]),
                ]
            },
            local=means(details),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "folder", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
