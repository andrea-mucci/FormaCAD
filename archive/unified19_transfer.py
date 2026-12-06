"""Replay a fixed, reviewed local NPZ gallery without fitting or changing any model."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import multi17, organic16 as o, unified19 as u
from .learn18_geometry import descriptors
from .unified19_data import read
from .unified19_eval import frozen, hits


@torch.inference_mode()
def compare(model, previous, stats):
    x = torch.as_tensor(np.asarray(stats), dtype=torch.float32)
    n = len(x)
    words = torch.zeros((n, 4), dtype=torch.long)
    p, v = x.unbind(1)
    point = model(x, words, u.visibility(["points"]).expand(n, -1))
    view = model(x, words, u.visibility(["views"]).expand(n, -1))
    positive = torch.eye(n, dtype=torch.bool)
    scores = {}
    for name, matrix in (
        ("gen19", point @ view.T),
        ("gen18", -torch.linalg.vector_norm(previous(p, 0)[:, None] - previous(v, 1), dim=2)),
        ("raw", -torch.linalg.vector_norm(p[:, None] - v, dim=2)),
    ):
        scores[name + "_points_to_views"] = hits(matrix, positive)
        scores[name + "_views_to_points"] = hits(matrix.T, positive)
    return scores


def run(previous, model_dir, reference, roots, output):
    model, old, training, baseline = frozen(model_dir, previous)
    expected = read(reference)
    o.check(expected["weights_sha256"] == baseline["weights_sha256"], "different reference weights")
    ids = expected["ids"]
    o.check(len(set(ids)) == len(ids) == expected["gallery"], "invalid gallery")
    inputs = {}
    for root in roots:
        for line in o.blob(root, "index.jsonl", o.LIMIT).splitlines():
            row = json.loads(line, object_pairs_hook=o.unique)
            key = row["asset_id"]
            if key in ids:
                o.check(key not in inputs, "ambiguous gallery ID")
                inputs[key] = (root, row)
    o.check(set(ids) == inputs.keys(), "missing reference item")
    stats = []
    hashes = []
    for k in ids:
        root, row = inputs[k]
        o.authorize(row["provenance"])
        o.check(
            row["provenance"]["rights"].get("local_evaluation", "allow") == "allow",
            "evaluation withheld",
        )
        raw = o.asset(root, dict(path=row["file"], sha256=row["sha256"]), o.LIMIT)
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            cloud, images = multi17.features(data)
        stats.append(descriptors(cloud.numpy(), images.numpy())[:2])
        hashes.append(o.digest(raw))
    scores = compare(model, old, stats)
    for label, ref in (("gen18", "learned"), ("raw", "raw_statistics")):
        for direction in ("points_to_views", "views_to_points"):
            for metric in ("top1", "top5"):
                o.check(
                    scores[label + "_" + direction][metric]
                    == expected["scores"][ref][direction][metric],
                    "reference replay mismatch",
                )
    o.write(
        output,
        dict(
            gallery=len(ids),
            ids=ids,
            array_sha256=hashes,
            weights_sha256=training["weights_sha256"],
            aligned=scores,
            gen18_replay_verified=True,
            scope="Aligned geometry only. Fixed prior gallery with related components and possible alternate exports. No training.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    run(args.previous, args.model, args.reference, args.roots, args.output)
