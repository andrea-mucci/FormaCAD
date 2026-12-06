"""Score the expanded model on earlier diagnostics and frozen separate-author descriptions."""

import argparse
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from . import relative, relative_plus
from .fixtures import write_json, write_rows
from .hybrid_data import worker
from .hybrid_eval import read, rows
from .relative_data import digest
from .relative_eval import predict, score

FRESH_SHA = "c8143d7a899ac37a6f1abc02f9722b99e2f03c4022defeba06d44be0452ddd4a"


def targets():
    path = relative_plus.RESULTS / "fresh.jsonl"
    if digest(path) != FRESH_SHA:
        raise ValueError("different author test")
    return rows(relative.ROOT / "results/relative/trials.jsonl"), rows(path)


def evaluate(run, jobs):
    report = read(run / "training.json")
    for name, h in report["hashes"].items():
        if digest(run / name) != h:
            raise ValueError("changed training artifacts")
    model = relative_plus.load(run / "relative.pt")
    original = relative.load()
    old, fresh = targets()
    demo = model.inspect(relative.DEMO)
    if demo["request"] != original.inspect(relative.DEMO)["request"]:
        raise ValueError("demo mismatch")
    write_json(run / "demo.json", demo)
    known = {tuple(r["words"]) for r in rows(run / "examples.jsonl")}
    overlap = sum(tuple(relative.parse(r["prompt"])[0]) in known for r in fresh)
    tasks = [(r, *predict(r, model)) for r in old + fresh] + [
        (r, *predict(r, original)) for r in fresh
    ]
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        scored = list(pool.map(score, tasks))
    updated = scored[: len(old) + len(fresh)]
    baseline = rows(relative.ROOT / "results/relative/scores.jsonl") + scored[len(updated) :]
    paired = []
    for a, b in zip(updated, baseline, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("target alignment")
        paired.append(dict(id=a["id"], split=a["split"], new=a, old=b))
    write_rows(run / "scores.jsonl", paired)
    groups = {}
    for split in sorted({r["split"] for r in paired}):
        group = [r for r in paired if r["split"] == split]
        groups[split] = dict(total=len(group))
        for key in ("old", "new"):
            g = [r[key] for r in group]
            clean = [r for r in g if r["prediction"] and not r["prediction"]["warnings"]]
            groups[split][key] = dict(
                compiled=sum(r["prediction"] is not None for r in g),
                no_warning=len(clean),
                correct_no_warning=sum(r["both"] for r in clean),
                **{k: sum(r[k] for r in g) for k in ("exact", "nominal", "edited", "both")},
            )
    write_json(
        run / "summary.json",
        dict(
            groups=groups,
            fresh_sha256=FRESH_SHA,
            overlap=overlap,
            scores_sha256=digest(run / "scores.jsonl"),
        ),
    )
    print(groups)


def replay():
    root = relative_plus.RESULTS
    if (
        digest(relative_plus.WEIGHTS) != read(root / "training.json")["hashes"]["relative.pt"]
        or digest(root / "scores.jsonl") != read(root / "summary.json")["scores_sha256"]
    ):
        raise ValueError("release drift")
    old, fresh = targets()
    parsers = {"old": relative.load(), "new": relative_plus.load()}
    for r, s in zip(old + fresh, rows(root / "scores.jsonl"), strict=True):
        for k, p in parsers.items():
            pred, error = predict(r, p)
            saved = s[k]["prediction"]
            if (
                pred is not None
                and saved is not None
                and not math.isclose(pred.pop("score"), saved.pop("score"), abs_tol=1e-5)
            ):
                raise ValueError("confidence mismatch")
            if r["id"] != s["id"] or pred != saved or error != s[k]["error"]:
                raise ValueError("prediction drift")
    print(
        f"Replayed both relative models on {len(old) + len(fresh)} requests without rebuilding geometry."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/relative-plus"))
    p.add_argument("--jobs", type=int, choices=range(1, 13), default=2)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    if a.replay:
        replay()
    else:
        evaluate(a.run, a.jobs)
