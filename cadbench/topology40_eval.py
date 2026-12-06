"""Paired review benchmark on held-out registered single-shell captures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from . import fusion38_data, organic16 as o, refine39 as r, refine39_data as data
from . import refine39_eval, refine39_guard, refine39_train as train, topology40 as t
from .organic16_mesh import check


def scores(pred, truth, source):
    result = refine39_eval.metrics(pred, truth, source)
    mask = pred >= 0.5
    xyz = truth.transpose(1, 2, 0)
    matches = t.correspondence(mask, ((i, xyz.any(i)) for i in range(3)))
    # Occupancy unsupported by a unit cross includes thin details and sharp corners.
    fine = truth & ~ndi.binary_opening(truth)
    result.update(
        thin_total=int(fine.sum()),
        thin_kept=int((mask & fine).sum()),
        **{k: sum(v[k] for v in matches.values()) for k in ("observed", "rendered", "matched")},
    )
    return result


@lru_cache(maxsize=1)
def model(weights):
    torch.set_num_threads(1)
    return *r.load(weights), o.digest(weights.read_bytes())


def score(job):
    weights, folder, row, condition, fields = job
    net, head, digest = model(weights)
    a = data.read(folder, row)
    obs = train.views(a, row["key"])[condition]
    base = r.coarse(net, obs)
    linear = r.interpolate(base)
    ids = r.select(base, obs[0])
    adaptive = r.apply(head, linear, ids, r.features(net, obs, linear, ids))
    guarded = refine39_guard.guard(linear, adaptive)
    projected, audit = t.project(adaptive, obs[2])
    blind, _ = t.project(adaptive, [None] * 3)
    methods = dict(
        linear=linear, adaptive=adaptive, guarded=guarded, blind=blind, projected=projected
    )
    if fields:
        path = fields / row["key"] / condition
        path.mkdir(parents=True)
        for name, pred in methods.items():
            r.archive(
                path / (name + ".npz"),
                pred,
                a["center"],
                a["span"],
                [v is not None for v in obs[2]],
                digest,
            )
    print(row["key"], condition, flush=True)
    return dict(
        key=row["key"],
        condition=condition,
        audit=audit,
        scores={k: scores(v, a["truth"], row["source"]) for k, v in methods.items()},
    )


def aggregate(records):
    check(records, "no cases")
    summary = {}
    for method in records[0]["scores"]:
        rows = [row["scores"][method] for row in records]
        means = {
            k: float(np.mean([r[k] for r in rows]))
            for k in ("iou", "boundary_f1", "grid_exact", "source_exact", "tunnels_exact")
        }
        totals = {
            k: sum(r[k] for r in rows)
            for k in ("thin_kept", "thin_total", "matched", "observed", "rendered")
        }
        denom = totals["observed"] + totals["rendered"]
        summary[method] = dict(
            **means,
            **totals,
            opening_f1=2 * totals["matched"] / denom if denom else None,
            thin_recall=totals["thin_kept"] / totals["thin_total"]
            if totals["thin_total"]
            else None,
        )
    return dict(designs=len({r["key"] for r in records}), cases=len(records), methods=summary)


def run(weights, dataset, output, workers, fields, extension_only):
    check(not output.exists() and (not fields or not fields.exists()), "choose fresh outputs")
    inputs = [weights] + [d / "manifest.json" for d in dataset]
    before = [o.digest(p.read_bytes()) for p in inputs]
    lineage = torch.load(weights, map_location="cpu", weights_only=True)["lineage"]["datasets"]
    check(lineage and before[1 : 1 + len(lineage)] == lineage, "changed training lineage")
    items, _ = train.rows(dataset)
    extra = dataset[len(lineage) :]
    check(
        all(row["group"].endswith("_test") for d, row in items if d in extra),
        "extension must contain only tests",
    )
    jobs = [
        (weights, d, row, c, fields)
        for c in fusion38_data.CONDITIONS
        for d, row in items
        if row["group"] == "real_test" and (not extension_only or d in extra)
    ]
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(score, jobs))
    check(before == [o.digest(p.read_bytes()) for p in inputs], "inputs changed")
    o.write(
        output,
        dict(
            private=True,
            redistribution="deny",
            weights=before[0],
            datasets=before[1:],
            extension_only=extension_only,
            records=records,
            summary=aggregate(records),
            by_view={
                c: aggregate([r for r in records if r["condition"] == c])
                for c in fusion38_data.CONDITIONS
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--fields", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--extension-only", action="store_true")
    os.umask(0o077)
    run(**vars(parser.parse_args()))
