"""Audit occupancy and connectivity at common 128³ reference cell centers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from . import benchmark23, demo23, field27, field27_train, field28, generate26
from . import learn18_data, observations23, organic16 as o
from .organic16_mesh import check, inspect, targets


def materialize(prob, ids, children):
    """Expand only for scoring. Index each child by Z, X, Y within its parent."""
    n = len(prob)
    check(prob.shape == (n,) * 3 and children.shape == (len(ids), 2, 2, 2), "invalid grid shape")
    check(
        ids.ndim == 1 and len(np.unique(ids)) == len(ids) and ((ids >= 0) & (ids < n**3)).all(),
        "invalid parent IDs",
    )
    cells = np.broadcast_to(prob.reshape(-1, 1, 1, 1), (n**3, 2, 2, 2)).copy()
    cells[ids] = children
    return cells.reshape(n, n, n, 2, 2, 2).transpose(0, 3, 1, 4, 2, 5).reshape((2 * n,) * 3)


def source(root, item):
    if root is None:
        return item, demo23.fixture(item)
    row, fp = item
    tri = learn18_data.triangles(root, row)
    check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
    return row["project_id"], tri


def cohort(root):
    return benchmark23.release(root, per_project=True) if root else list(demo23.NAMES)


def score(job):
    root, item, old, new = job
    torch.set_num_threads(1)
    project, tri = source(root, item)
    p, n, front, center, span = observations23.frame(targets(tri)[1])
    obs = p, n, front
    model = field28.load(new)
    raw = field27.infer(dict(previous=field27.load(old), trained=model), obs, 64)
    prob, info, ids, children, _ = field28.refine(model, obs, raw["trained"])
    truth = generate26.raster(tri, center, span, 128)
    check(truth.any(), "empty grid")
    band = ndi.binary_dilation(truth) ^ ndi.binary_erosion(truth)
    metrics = {}
    for key, v in {**raw, "fused": prob}.items():
        mask = (v >= 0.5).repeat(2, 0).repeat(2, 1).repeat(2, 2)
        metrics[key] = field27_train.metrics(mask, truth, band)
    sparse = materialize(prob, ids, children) >= 0.5
    metrics["sparse"] = field27_train.metrics(sparse, truth, band)
    return dict(project=project, queries=64**3 + info["child_queries"], metrics=metrics)


def summarize(rows):
    check(rows, "empty grid benchmark")
    first = rows[0]["metrics"]
    return dict(
        projects=len(rows),
        mean_queries=float(np.mean([r["queries"] for r in rows])),
        methods={
            k: {m: float(np.mean([r["metrics"][k][m] for r in rows])) for m in first[k]}
            for k in first
        },
    )


def run(root, old, new, output, workers):
    if root:
        field27.check_release(old, root)
        field28.check_release(new, root)
    items = cohort(root)
    output.mkdir(parents=True)
    o.write(
        output / "manifest.json",
        dict(
            index=o.digest((root / "bounded/index.jsonl").read_bytes()) if root else None,
            weights=[o.digest(f.read_bytes()) for f in (old, new)],
        ),
    )
    rows = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, row in enumerate(pool.map(score, [(root, item, old, new) for item in items])):
            o.write(output / f"case-{i:03}.json", row)
            rows.append(row)
            print(i + 1, len(items), flush=True)
    o.write(output / "summary.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("field27", "field28", "output", "root"):
        parser.add_argument("--" + name, type=Path, required=name != "root")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.field27, args.field28, args.output, args.workers)
