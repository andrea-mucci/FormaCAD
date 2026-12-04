"""Paired Gen-11/12 geometry comparisons, with separate single-reader scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from pathlib import Path
import sys

from . import (
    bench12,
    cases12,
    gen11,
    gen12,
    human7_intake as keys,
    measure10,
    model12,
    model12_data,
    prose11,
    wording8,
    wording9,
    wording11,
)
from .hybrid_native import require

b = bench12.base.b
PINS = {
    "wording": "90c1513e50230f60b39e07fc38c8d4b625b5d23a8f99580a7d7a451abbd939d5",
    "prose": "432b4a8a83dbd25327199eb623a39a2acbffae01f4ceab5563e026c266e523d3",
}
CASES = "dd0cca6915315672905eefeeddcd4794be11689db21baf0a612fdc9d638a8576"
BOTH = ("gen11", "gen12")
ALL = (*BOTH, "small", "large")


def inputs():
    require(b.digest(Path(cases12.__file__)) == CASES, "Changed evaluation cases")
    yield from wording11.inputs()
    yield from prose11.inputs()
    yield from cases12.inputs()
    yield from cases12.formulas()


@cache
def model(name):
    if name == "gen11":
        return gen11.load()
    if name == "gen12":
        return gen12.load()
    return gen12.load(
        strict=True, long_weights=model12.SMALL if name == "small" else model12.WEIGHTS
    )


def evaluate(task):
    q = task["request"]
    edit = wording8.edits(q) if q else None
    refs = [wording8.oracle(q, e) for e in ({}, edit)] if q else None
    versions = ALL if task["suite"].startswith(("long_", "new12_")) else BOTH
    return (
        task
        | dict(edit=edit)
        | {v: wording8.score(model(v), task["text"], q, edit, refs) for v in versions}
    )


def totals(rows):
    short = [r for r in rows if "small" not in r]
    long = [r for r in rows if "small" in r]
    return wording9.summary(short, BOTH) | wording9.summary(long, ALL)


def overlap(tasks):
    train = list(model12_data.public_rows())
    fresh = [r for r in tasks if r["suite"].startswith("new12_")]
    layouts = [r["request"] for r in fresh if r["suite"] == "new12_labelled"]

    def count(key):
        seen = {key(r["request"]) for r in train}
        return sum(key(q) in seen for q in layouts)

    texts = {keys.wording(r["text"]) for r in train}
    return dict(
        training=len(train),
        prompts=len(fresh),
        layouts=len(layouts),
        shared_prompts=sum(keys.wording(r["text"]) in texts for r in fresh),
        shared_graphs=count(keys.graph_key),
        familiar_structures=count(measure10.structure),
        familiar_orders=count(keys.order),
    )


def check_prior(rows):
    before = []
    for name, pin in PINS.items():
        path = b.ROOT / "results/gen11" / (name + ".json")
        require(b.digest(path) == pin, "Changed Gen-11 baseline")
        before.extend(json.loads(path.read_text())["rows"])
    prior = [r for r in rows if not r["suite"].startswith("new12_")]
    for old, new in zip(before, prior, strict=True):
        require(
            all(old[k] == new[k] for k in ("text", "request", "edit", "gen11")),
            "Changed Gen-11 rerun: " + old["text"],
        )


def run(jobs):
    tasks = list(inputs())
    require(len({r["text"] for r in tasks}) == len(tasks), "Repeated request")
    weights = bench12.weights()
    # Evaluate new cases first, restore the published ordering for comparisons.
    order = sorted(
        range(len(tasks)), key=lambda i: not tasks[i]["suite"].startswith(("new12_", "long_"))
    )
    rows = [None] * len(tasks)
    with ProcessPoolExecutor(jobs, initializer=b.worker) as pool:
        for n, (i, row) in enumerate(
            zip(order, pool.map(evaluate, [tasks[j] for j in order]), strict=True), 1
        ):
            rows[i] = row
            if n % 20 == 0:
                print(n, file=sys.stderr, flush=True)
    require(bench12.weights() == weights, "Changed weights")
    check_prior(rows)
    return dict(
        weights=weights,
        baseline=PINS,
        cases=CASES,
        inputs_sha256=b.fingerprint(tasks),
        overlap=overlap(tasks),
        totals=totals(rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, sort_keys=True, allow_nan=False))
