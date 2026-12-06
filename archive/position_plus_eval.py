"""Paired geometry comparison on two historical splits and an author-separated test."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .fixtures import write_rows, write_json
from .hybrid_data import worker
from .hybrid_eval import rows, read, index
from .position import ROOT, load as original, parse, WEIGHTS as OLD_WEIGHTS
from .position_data import digest, trials
from .position_eval import score
from .position_plus import RESULTS, WEIGHTS, load, dataset

FRESH = "f3efc8823f807da1008afcf0c71debc4eb14f3727b585a2ea9c2cc3474ebf973"


def sources():
    path = RESULTS / "fresh.jsonl"
    if digest(path) != FRESH:
        raise ValueError("changed separate test")
    data = list(trials()) + rows(path)
    index(data)
    for r in data:
        p = r["request"]["parameters"]
        values = [v for _, ms in parse(r["prompt"]) for _, v in ms]
        if (
            set(r["bindings"]) != p.keys()
            or [p[k] for k in r["bindings"]] != values
            or len(values) != len(p)
        ):
            raise ValueError("inconsistent mention order " + r["id"])
        edits = r["request"]["edits"]
        if len(edits) != 1 or len(edits[0]) != 1:
            raise ValueError("expected a single explicit edit")
    return data


def infer(model, r):
    try:
        return model.inspect(r["prompt"]), None
    except ValueError as exc:
        return None, str(exc)


def compare(task):
    r, new, old, previous = task
    result = score((r, *new))
    if previous is None:
        previous = score((r, *old))
    elif old != (previous["prediction"], previous["error"]):
        if (
            old[0] is None
            or previous["prediction"] is None
            or old[0]["request"] != previous["prediction"]["request"]
            or old[0]["bindings"] != previous["prediction"]["bindings"]
        ):
            raise ValueError("changed baseline")
    result["original"] = {
        k: previous[k] for k in ("both", "nominal", "edited", "exact", "prediction", "error")
    }
    return result


def stats(group):
    clean = [r for r in group if r["prediction"] and not r["prediction"]["warnings"]]
    return dict(
        total=len(group),
        original=sum(r["original"]["both"] for r in group),
        compiled=sum(r["prediction"] is not None for r in group),
        exact=sum(r["exact"] for r in group),
        nominal=sum(r["nominal"] for r in group),
        both=sum(r["both"] for r in group),
        no_warning=len(clean),
        wrong_without_warning=sum(not r["both"] for r in clean),
        gains=sum(r["both"] and not r["original"]["both"] for r in group),
        losses=sum(not r["both"] and r["original"]["both"] for r in group),
    )


def evaluate(path, out, jobs, training=RESULTS / "training.json"):
    report = read(training)
    oldroot = ROOT / "results/position"
    if (
        digest(path) != report["weights"]
        or digest(OLD_WEIGHTS) != read(oldroot / "training.json")["hashes"]["position.pt"]
        or digest(oldroot / "scores.jsonl") != read(oldroot / "summary.json")["scores_sha256"]
    ):
        raise ValueError("changed benchmark inputs")
    baseline = index(rows(oldroot / "scores.jsonl"))
    train = list(dataset())
    raw = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in train).encode()
    if hashlib.sha256(raw).hexdigest() != report["clauses"]:
        raise ValueError("changed supervision")
    texts = {tuple(r["words"]) for r in train}
    orders = {(r["kind"], tuple(r["fields"])) for r in train}
    old, new = original(), load(path)
    tasks = []
    overlap = {}
    for r in sources():
        s = r["split"]
        overlap.setdefault(s, 0)
        pos = 0
        for words, ms in parse(r["prompt"]):
            overlap[s] += tuple(words) in texts
            names = r["bindings"][pos : pos + len(ms)]
            pos += len(ms)
            if s == "order":
                kind = (
                    "plate"
                    if "_" not in names[0]
                    else r["request"]["openings"][int(names[0][1]) - 1]["kind"]
                )
                if (kind, tuple(n.split("_")[-1] for n in names)) in orders:
                    raise ValueError("field order overlap")
        prior = baseline.pop(r["id"], None)
        if s != "fresh" and (prior is None or any(prior[k] != v for k, v in r.items())):
            raise ValueError("source mismatch")
        tasks.append((r, infer(new, r), infer(old, r), prior))
    if baseline:
        raise ValueError("missing historical targets")
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        scored = list(pool.map(compare, tasks))
    groups = {s: stats([r for r in scored if r["split"] == s]) for s in overlap}
    write_rows(out / "scores.jsonl", scored)
    write_json(
        out / "summary.json",
        dict(
            groups=groups,
            overlapping_normalized_clauses=overlap,
            fresh_sha256=FRESH,
            weights=digest(path),
            scores=digest(out / "scores.jsonl"),
        ),
    )
    print(groups, overlap)


def replay(path):
    report = read(RESULTS / "summary.json")
    if digest(path) != report["weights"] or digest(RESULTS / "scores.jsonl") != report["scores"]:
        raise ValueError("changed weights or scores")
    models = [original(), load(path)]
    n = 0
    for r, saved in zip(sources(), rows(RESULTS / "scores.jsonl"), strict=True):
        if any(saved[k] != v for k, v in r.items()):
            raise ValueError("source mismatch")
        for model, record in zip(models, [saved["original"], saved], strict=True):
            pred, error = infer(model, r)
            if (
                error != record["error"]
                or (pred is None) != (record["prediction"] is None)
                or (
                    pred
                    and any(
                        pred[k] != record["prediction"][k]
                        for k in ("request", "warnings", "bindings", "kinds")
                    )
                )
            ):
                raise ValueError("prediction mismatch " + r["id"])
        n += 1
    print(f"Replayed both placement models for {n} requests. Geometry was not recomputed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path, default=Path("runs/position-plus-eval"))
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    p.add_argument("--training", type=Path, default=RESULTS / "training.json")
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    if a.replay:
        replay(a.checkpoint)
    else:
        evaluate(a.checkpoint, a.output, a.jobs, a.training)
