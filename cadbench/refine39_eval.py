"""Compare nearest, interpolated and learned adaptive predictions on one fine target."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from . import fusion38_data, organic16 as o, refine39 as r, refine39_data as data
from . import refine39_train as train
from .intake38 import betti
from .organic16_mesh import check


def metrics(pred, truth, source=None):
    a = pred >= 0.5
    check(a.shape == truth.shape and truth.dtype == bool and truth.any(), "invalid target")
    b = betti(a)
    u = a & ~ndi.binary_erosion(a)
    v = truth & ~ndi.binary_erosion(truth)
    result = dict(
        iou=float((a & truth).sum() / (a | truth).sum()),
        boundary_f1=float(2 * (u & v).sum() / (u.sum() + v.sum())),
        grid_exact=int(b == betti(truth)),
        counts=b,
    )
    if source is not None:
        result.update(source_exact=int(b == source), tunnels_exact=int(b[1] == source[1]))
    return result


@lru_cache(maxsize=1)
def models(weights):
    torch.set_num_threads(1)
    return [r.load(path) for path in weights]


def score(job):
    weights, folder, row, condition, fields = job
    nets = models(weights)
    model = nets[0][0]
    a = data.read(folder, row)
    obs = train.views(a, row["key"])[condition]
    base = r.coarse(model, obs)
    linear = r.interpolate(base)
    ids = r.select(base, obs[0])
    x = r.features(model, obs, linear, ids)
    results = {}
    if fields:
        dest = fields / row["key"] / condition
        dest.mkdir(parents=True)

        def save(name, p, path):
            r.archive(
                dest / (name + ".npz"),
                p,
                a["center"],
                a["span"],
                [v is not None for v in obs[2]],
                o.digest(path.read_bytes()),
            )

        save("coarse", base, weights[0])
        save("linear", linear, weights[0])
    predictions = dict(nearest=base.repeat(2, 0).repeat(2, 1).repeat(2, 2), linear=linear)
    for i, (_, head) in enumerate(nets):
        pred = r.apply(head, linear, ids, x)
        predictions["adaptive_" + str(i)] = pred
        if i == 0:
            # Selection order is prefix-stable. Reuse independent pointwise
            # predictions for the first 2,048 parents at the smaller budget.
            small = linear.copy()
            prefix = ids[: 2048 * 8]
            small.ravel()[prefix] = pred.ravel()[prefix]
            predictions["small_first_seed"] = small
        if fields and i == 0:
            save("adaptive", pred, weights[0])
    for name, p in predictions.items():
        results[name] = metrics(p, a["truth"], row["source"])
    errors = ((linear >= 0.5) != a["truth"]).ravel()
    print(row["group"], row["key"], condition, flush=True)
    return dict(
        key=row["key"],
        group=row["group"],
        condition=condition,
        queries=len(ids),
        linear_errors=int(errors.sum()),
        selected_errors=int(errors[ids].sum()),
        source=row["source"],
        target=betti(a["truth"]),
        results=results,
    )


def aggregate(records):
    result = {}
    for group in sorted({row["group"] for row in records}):
        rows = [row for row in records if row["group"] == group]
        scores = {}
        for method, example in rows[0]["results"].items():
            scores[method] = {
                k: float(np.mean([row["results"][method][k] for row in rows]))
                for k in example
                if k != "counts"
            }
        result[group] = dict(
            designs=len({row["key"] for row in rows}),
            cases=len(rows),
            mean_queries=float(np.mean([row["queries"] for row in rows])),
            linear_errors=sum(row["linear_errors"] for row in rows),
            selected_errors=sum(row["selected_errors"] for row in rows),
            uniform_expected_errors=sum(
                row["linear_errors"] * row["queries"] / 64**3 for row in rows
            ),
            scores=scores,
        )
    return result


def run(weights, dataset, output, workers, fields, condition, extension_only=False):
    digests = [o.digest(p.read_bytes()) for p in weights]
    check(weights and len(set(digests)) == len(weights), "missing or repeated checkpoints")
    items, _ = train.rows(dataset)
    actual = [o.digest((d / "manifest.json").read_bytes()) for d in dataset]
    reference = None
    for path in weights:
        state = torch.load(path, map_location="cpu", weights_only=True)
        lineage = state["lineage"]
        check(
            lineage["datasets"] == actual[: len(lineage["datasets"])]
            and all(
                row["group"].endswith("_test")
                for d, row in items
                if d in dataset[len(lineage["datasets"]) :]
            ),
            "changed training data or invalid evaluation extension",
        )
        if reference is None:
            reference = state["parent"]
            first = lineage
        check(
            lineage == first
            and all(torch.equal(v, state["parent"][k]) for k, v in reference.items()),
            "inconsistent parent",
        )
    if extension_only:
        items = [(d, row) for d, row in items if d in dataset[len(first["datasets"]) :]]
    jobs = [
        (tuple(weights), d, row, c, fields if row["group"] == "real_test" else None)
        for c in (condition or fusion38_data.CONDITIONS)
        for d, row in items
        if row["group"].endswith("_test")
    ]
    check(jobs and not output.exists(), "missing test cases or existing output")
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(score, jobs))
    check(digests == [o.digest(p.read_bytes()) for p in weights], "changed checkpoints")
    check(
        actual == [o.digest((d / "manifest.json").read_bytes()) for d in dataset],
        "changed datasets",
    )
    o.write(
        output,
        dict(
            private=True,
            weights=digests,
            datasets=actual,
            summary=aggregate(records),
            records=records,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "dataset"):
        parser.add_argument("--" + name, type=Path, action="append", required=True)
    parser.add_argument("--extension-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fields", type=Path)
    parser.add_argument("--condition", choices=fusion38_data.CONDITIONS, action="append")
    parser.add_argument("--workers", type=int, default=2)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
