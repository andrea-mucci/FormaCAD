"""Evaluate topology preservation at fixed neural query cost on 128³ references."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import zipfile

import numpy as np
from scipy import ndimage as ndi
import torch

from . import (
    field26,
    field27,
    field27_train,
    field28,
    field28_train,
    field29,
    generate26,
    grid28,
    observations23,
    organic16 as o,
)
from .organic16_mesh import check, targets


def metrics(mask, truth, band, signature):
    out = field27_train.metrics(mask, truth, band)
    sig = field29.signature(mask)
    return dict(
        **out, tunnels_exact=int(sig[1] == signature[1]), topology_exact=int(sig == signature)
    )


def score(job):
    root, item, weights, path, synthetic = job
    torch.set_num_threads(1)
    if synthetic:
        _, solid, obs = field28_train.shape(item, True)
        project = str(item)
        center, span = np.zeros(3), np.ones(3)
    else:
        project, tri = grid28.source(root, item)
        p, n, front, center, span = observations23.frame(targets(tri)[1])
        obs = p, n, front
    model = field28.load(weights)
    base = field27.infer(dict(model=model), obs, 64)["model"]
    prob, info, ids, children, _ = field28.refine(model, obs, base)
    scores, details = field29.refine(prob, ids, children)
    try:
        mesh = field29.surface(scores, center, span)
        error = None
    except ValueError as exc:
        mesh = np.empty((0, 3, 3))
        error = str(exc)
    truth = (
        solid(field26.grid(128).reshape(-1, 3)).reshape((128,) * 3)
        if synthetic
        else generate26.raster(tri, center, span, 128)
    )
    check(truth.any(), "empty reference")
    band = ndi.binary_dilation(truth) ^ ndi.binary_erosion(truth)
    sig = field29.signature(truth)
    sparse = grid28.materialize(prob, ids, children)
    masks = dict(
        parent=(prob >= 0.5).repeat(2, 0).repeat(2, 1).repeat(2, 2),
        sparse=sparse >= 0.5,
        projected=scores >= 0.5,
    )
    measured = {k: metrics(v, truth, band, sig) for k, v in masks.items()}
    if len(mesh):
        try:
            sampled = generate26.raster(mesh, center, span, 128)
        except ValueError as exc:
            if str(exc) != "unpaired surface crossings":
                raise
            # Break exact ties between scanlines and vertices by less than
            # one millionth of a cell. Reference samples remain fixed.
            jitter = np.array([1, 1.3, 1.7]) * span * 1e-9
            sampled = generate26.raster(mesh, center + jitter, span, 128)
        measured["surface"] = (
            measured["projected"]
            if np.array_equal(sampled, masks["projected"])
            else metrics(sampled, truth, band, sig)
        )
    archive = path.with_suffix(".npz")
    arrays = dict(scores=scores, triangles_mm=mesh, center_mm=center, span_mm=span)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for key, value in arrays.items():
            with z.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    row = dict(
        project=project,
        sha256=o.digest(archive.read_bytes()),
        reference=sig,
        queries=64**3 + info["child_queries"],
        details=details,
        triangles=len(mesh),
        error=error,
        metrics=measured,
    )
    o.write(path, row)
    return row


def summarize(rows):
    check(rows, "empty benchmark")
    result = {}
    for name in ["parent", "sparse", "projected", "surface"]:
        values = [r["metrics"][name] for r in rows if name in r["metrics"]]
        result[name] = dict(count=len(values))
        if values:
            result[name].update({k: float(np.mean([v[k] for v in values])) for k in values[0]})
    return dict(
        projects=len(rows),
        mean_queries=float(np.mean([r["queries"] for r in rows])),
        methods=result,
    )


def run(root, weights, output, workers, synthetic):
    if root:
        field28.check_release(weights, root)
    items = range(48) if synthetic else grid28.cohort(root)
    output.mkdir(parents=True)
    o.write(
        output / "manifest.json",
        dict(
            weights=o.digest(weights.read_bytes()),
            index=o.digest((root / "bounded/index.jsonl").read_bytes()) if root else None,
            synthetic=synthetic,
        ),
    )
    jobs = [
        (root, item, weights, output / f"case-{i:03}.json", synthetic)
        for i, item in enumerate(items)
    ]
    rows = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for row in pool.map(score, jobs):
            rows.append(row)
            print(len(rows), len(items), row["error"], flush=True)
    o.write(output / "summary.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path)
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.weights, args.output, args.workers, args.synthetic)
