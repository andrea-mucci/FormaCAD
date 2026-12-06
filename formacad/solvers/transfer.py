"""Evaluate a frozen private metric on separate, trusted, aligned local collections."""

import argparse
import io
import json
from pathlib import Path
import numpy as np
import torch
import formacad.models.profile_learning as profile_learning_module
import formacad.models.primitives as primitives_module
import formacad.data.sources as sources_module


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=sources_module.unique)


def training_run(training):
    summary = read(training / "summary.json")
    for name, key in [("model.pt", "weights_sha256"), ("split.json", "split_sha256")]:
        sources_module.check(
            sources_module.digest((training / name).read_bytes()) == summary[key],
            "training artifact mismatch",
        )
    split = read(training / "split.json")
    sources_module.check(
        not set(split["train"]).intersection(split["holdout"]),
        "overlapping training and holdout IDs",
    )
    return profile_learning_module.load(training / "model.pt"), split


def records(roots):
    seen = set()
    for root in roots:
        rows = (root / "index.jsonl").read_text().splitlines()
        sources_module.check(
            len(rows) == read(root / "summary.json")["accepted"], "incomplete gallery input"
        )
        for line in rows:
            e = json.loads(line, object_pairs_hook=sources_module.unique)
            p = e["provenance"]
            sources_module.authorize(p)
            key = p["asset_id"]
            sources_module.check(
                key == e["asset_id"] and key not in seen, "duplicate or inconsistent ID"
            )
            seen.add(key)
            raw = sources_module.blob(root, e["file"], sources_module.LIMIT)
            sources_module.check(
                sources_module.digest(raw) == e["sha256"], "surface digest mismatch"
            )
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
        sources_module.check(
            e["asset_id"] not in split["accepted"]
            and not any((k, p[k]) in blocked for k in fields),
            "overlap with model development pool",
        )
        fingerprint = e["mesh"]["normalized_sha256"]
        sources_module.check(fingerprint not in excluded, "repeated geometry")
        excluded.add(fingerprint)
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            pairs.append(tuple(t.numpy() for t in primitives_module.features(arrays)))
        ids.append(e["asset_id"])
    sources_module.check(2 <= len(ids) <= 2048, "expected 2 to 2048 gallery records")
    baselines = {
        "gen17": primitives_module.load(),
        "gen17_pose": primitives_module.load(primitives_module.DEFAULT.with_name("pose17.pt")),
    }
    return dict(
        scope="Aligned instance retrieval on separate sources. Related components and alternate exports may remain. No language or independent creator claim.",
        gallery=len(ids),
        ids=ids,
        weights_sha256=sources_module.digest((training / "model.pt").read_bytes()),
        scores=profile_learning_module.evaluate(pairs, model, baselines),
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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {"learn18": "profile_learning_module", "multi17": "primitives_module", "o": "sources_module"},
)
