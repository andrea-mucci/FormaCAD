"""Rescore the published language tasks with both Gen-13 routes and pinned Gen-12 decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from . import bench13, gen13, wording8, wording9, wording12
from .hybrid_native import require

PIN = "7a03845824bdec1e501c8976a2fa1822248ce6c92e8e9daa6c58a1ca19e97072"
b = wording12.b


@cache
def parser(strict):
    return gen13.load(strict=strict)


def evaluate(task):
    q = task["request"]
    edit = wording8.edits(q) if q else None
    refs = [wording8.oracle(q, e) for e in ({}, edit)] if q else None
    return (
        task
        | dict(edit=edit)
        | {
            k: wording8.score(parser(strict), task["text"], q, edit, refs)
            for k, strict in (("gen13", False), ("reader13", True))
        }
    )


def run(jobs):
    path = b.ROOT / "results/gen12/wording.json"
    require(b.digest(path) == PIN, "Changed baseline")
    old = json.loads(path.read_text())["rows"]
    tasks = list(wording12.inputs())
    weights = bench13.weights()
    with ProcessPoolExecutor(jobs, initializer=b.worker) as pool:
        rows = list(pool.map(evaluate, tasks))
    for r, prev in zip(rows, old, strict=True):
        require(
            all(r[k] == prev[k] for k in ("text", "suite", "request", "edit")), "Different case"
        )
        r["gen12"] = prev["gen12"]
    require(weights == bench13.weights(), "Changed weights")
    return dict(
        weights=weights,
        baseline=PIN,
        totals=wording9.summary(rows, ("gen12", "gen13", "reader13")),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, sort_keys=True, allow_nan=False))
