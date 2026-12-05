"""Evaluate a frozen private metric on separate, trusted, aligned local collections."""

import argparse
import io
import json
from pathlib import Path
import numpy as np
import torch
from . import learn18, multi17, organic16 as o


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=o.unique)


def training_run(training):
    summary = read(training / "summary.json")
    for name, key in [("model.pt", "weights_sha256"), ("split.json", "split_sha256")]:
        o.check(
            o.digest((training / name).read_bytes()) == summary[key], "training artifact mismatch"
        )
    split = read(training / "split.json")
    o.check(
        not set(split["train"]).intersection(split["holdout"]),
        "overlapping training and holdout IDs",
    )
    return learn18.load(training / "model.pt"), split


def records(roots):
    seen = set()
    for root in roots:
        rows = (root / "index.jsonl").read_text().splitlines()
        o.check(len(rows) == read(root / "summary.json")["accepted"], "incomplete gallery input")
        for line in rows:
            e = json.loads(line, object_pairs_hook=o.unique)
            p = e["provenance"]
            o.authorize(p)
            key = p["asset_id"]
            o.check(key == e["asset_id"] and key not in seen, "duplicate or inconsistent ID")
            seen.add(key)
            raw = o.blob(root, e["file"], o.LIMIT)
            o.check(o.digest(raw) == e["sha256"], "surface digest mismatch")
            yield e, raw


def evaluate(training, roots):
    model, split = training_run(training)
    excluded = set(split["normalized"].values())
    fields = ("source", "project_id", "family_id", "sha256")
    blocked = {(k, p[k]) for p in split["accepted"].values() for k in fields}
    pairs = []
    ids = []
    for e, raw in records(roots):
        p = e["provenance"]
        o.check(
            e["asset_id"] not in split["accepted"]
            and not any((k, p[k]) in blocked for k in fields),
            "overlap with model development pool",
        )
        fingerprint = e["mesh"]["normalized_sha256"]
        o.check(fingerprint not in excluded, "repeated geometry")
        excluded.add(fingerprint)
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            pairs.append(tuple(t.numpy() for t in multi17.features(arrays)))
        ids.append(e["asset_id"])
    o.check(2 <= len(ids) <= 2048, "expected 2 to 2048 gallery records")
    baselines = {
        "gen17": multi17.load(),
        "gen17_pose": multi17.load(multi17.DEFAULT.with_name("pose17.pt")),
    }
    return dict(
        scope="Aligned instance retrieval on separate sources. Related components and alternate exports may remain. No language or independent creator claim.",
        gallery=len(ids),
        ids=ids,
        weights_sha256=o.digest((training / "model.pt").read_bytes()),
        scores=learn18.evaluate(pairs, model, baselines),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = evaluate(args.training, args.dataset)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
