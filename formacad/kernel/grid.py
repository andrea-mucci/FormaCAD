"""Audit occupancy and connectivity at common 128³ reference cell centers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

import formacad.eval.section_benchmark as section_benchmark_module
import formacad.cli.section_demo as section_demo_module
import formacad.models.spatial_field as spatial_field_module
import formacad.models.train_spatial_field as train_spatial_field_module
import formacad.models.occupancy as occupancy_module
import formacad.cli.field_generation as field_generation_module
import formacad.data.profile_examples as profile_examples_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check, inspect, targets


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
        return item, section_demo_module.fixture(item)
    row, fp = item
    tri = profile_examples_module.triangles(root, row)
    check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
    return row["project_id"], tri


def cohort(root):
    return (
        section_benchmark_module.release(root, per_project=True)
        if root
        else list(section_demo_module.NAMES)
    )


def score(job):
    root, item, old, new = job
    torch.set_num_threads(1)
    project, tri = source(root, item)
    p, n, front, center, span = observations_module.frame(targets(tri)[1])
    obs = p, n, front
    model = occupancy_module.load(new)
    raw = spatial_field_module.infer(
        dict(previous=spatial_field_module.load(old), trained=model), obs, 64
    )
    prob, info, ids, children, _ = occupancy_module.refine(model, obs, raw["trained"])
    truth = field_generation_module.raster(tri, center, span, 128)
    check(truth.any(), "empty grid")
    band = ndi.binary_dilation(truth) ^ ndi.binary_erosion(truth)
    metrics = {}
    for key, v in {**raw, "fused": prob}.items():
        mask = (v >= 0.5).repeat(2, 0).repeat(2, 1).repeat(2, 2)
        metrics[key] = train_spatial_field_module.metrics(mask, truth, band)
    sparse = materialize(prob, ids, children) >= 0.5
    metrics["sparse"] = train_spatial_field_module.metrics(sparse, truth, band)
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
        spatial_field_module.check_release(old, root)
        occupancy_module.check_release(new, root)
    items = cohort(root)
    output.mkdir(parents=True)
    sources_module.write(
        output / "manifest.json",
        dict(
            index=sources_module.digest((root / "bounded/index.jsonl").read_bytes())
            if root
            else None,
            weights=[sources_module.digest(f.read_bytes()) for f in (old, new)],
        ),
    )
    rows = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, row in enumerate(pool.map(score, [(root, item, old, new) for item in items])):
            sources_module.write(output / f"case-{i:03}.json", row)
            rows.append(row)
            print(i + 1, len(items), flush=True)
    sources_module.write(output / "summary.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("field27", "field28", "output", "root"):
        parser.add_argument("--" + name, type=Path, required=name != "root")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.field27, args.field28, args.output, args.workers)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "benchmark23": "section_benchmark_module",
        "demo23": "section_demo_module",
        "field27": "spatial_field_module",
        "field27_train": "train_spatial_field_module",
        "field28": "occupancy_module",
        "generate26": "field_generation_module",
        "learn18_data": "profile_examples_module",
        "observations23": "observations_module",
        "o": "sources_module",
    },
)
