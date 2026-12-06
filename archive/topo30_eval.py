"""Paired occupancy benchmark against Gen-29 and a fixed smoothing control."""

import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from . import field29, field29_eval, organic16, topo30, topo30_train
from .organic16_mesh import check


def evaluate(model, prob, ids, children):
    candidates = dict(topo30.candidates(prob))
    name, mask = topo30.rank(model, prob, candidates)
    control = candidates["smooth-0.9-0.5"]
    old = field29.refine(prob, ids, children)[0] >= 0.5
    fixed = topo30.refine(prob, ids, children, control)[0] >= 0.5
    learned, info = topo30.refine(prob, ids, children, mask)
    return name, info, dict(gen29=old, fixed=fixed, learned=learned >= 0.5)


def score(model, path, training):
    with np.load(path, allow_pickle=False) as data:
        name, info, masks = evaluate(model, data["prob"], data["ids"], data["children"])
        truth = data["truth"]
        check(organic16.digest(np.packbits(truth).tobytes()) not in training, "training overlap")
        sig = field29.signature(truth)
        band = ndi.binary_dilation(truth) ^ ndi.binary_erosion(truth)
        metrics = {k: field29_eval.metrics(v, truth, band, sig) for k, v in masks.items()}
        return dict(
            project=str(data["project"]),
            candidate=name,
            details=info,
            reference=sig,
            metrics=metrics,
        )


def summarize(rows):
    check(rows and len({r["project"] for r in rows}) == len(rows), "empty or repeated project")
    methods = {}
    for k in rows[0]["metrics"]:
        values = [r["metrics"][k] for r in rows]
        methods[k] = {m: float(np.mean([v[m] for v in values])) for m in values[0]}
    return dict(
        projects=len(rows), methods=methods, choices=dict(Counter(r["candidate"] for r in rows))
    )


def run(folders, weights, ranker, output):
    torch.set_num_threads(1)
    model = topo30.load(ranker, weights)
    training = set(torch.load(ranker, map_location="cpu", weights_only=True)["training"])
    output.mkdir(parents=True)
    rows = []
    for folder in folders:
        for path in topo30_train.dataset(folder, weights, False):
            row = score(model, path, training)
            organic16.write(output / f"case-{len(rows):05}.json", row)
            rows.append(row)
            print(len(rows), flush=True)
    organic16.write(
        output / "manifest.json",
        dict(
            weights=organic16.digest(weights.read_bytes()),
            ranker=organic16.digest(ranker.read_bytes()),
            inputs=[
                organic16.digest((folder / "manifest.json").read_bytes()) for folder in folders
            ],
        ),
    )
    organic16.write(output / "summary.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for key in ("weights", "ranker", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
