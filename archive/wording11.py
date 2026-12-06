"""Compare generation and edits against Gen-10, including longer feature chains."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from pathlib import Path
from . import bench11, gen10, gen11, long11_cases, model11, wording8, wording9, wording10
from .hybrid_native import require

b = bench11.base.b
PRIOR = b.ROOT / "results/gen10/wording.json"
PIN = "991b94c5456111c1c68b63aa381782d9bb9b5e973c66cae0c5e5dc403b08fc67"
CASES = "4ab4d6c768c9d3c1bd82464f1be078ec990cf88aa704888fb3c74f5d43c8bc6c"
VERSIONS = ("gen10", "gen11")
LONG = (*VERSIONS, "small", "large")


@cache
def model(version):
    if version == "gen10":
        return gen10.load()
    if version == "gen11":
        return gen11.load()
    return gen11.load(
        strict=True, long_weights=model11.SMALL if version == "small" else model11.WEIGHTS
    )


def inputs():
    require(b.digest(Path(long11_cases.__file__)) == CASES, "Changed long probes")
    yield from wording10.inputs()
    yield from long11_cases.inputs()


def evaluate(case):
    q = case["request"]
    edit = wording8.edits(q) if q else None
    refs = [wording8.oracle(q, e) for e in ({}, edit)] if q else None
    versions = LONG if case["suite"].startswith("long_") else VERSIONS
    return (
        case
        | dict(edit=edit)
        | {v: wording8.score(model(v), case["text"], q, edit, refs) for v in versions}
    )


def summary(rows):
    old = [r for r in rows if not r["suite"].startswith("long_")]
    new = [r for r in rows if r["suite"].startswith("long_")]
    return wording9.summary(old, VERSIONS) | wording9.summary(new, LONG)


def overlap():
    from . import model11_data, human7_intake as keys, measure10

    train = list(model11_data.public_rows())
    tasks = list(long11_cases.inputs())
    layouts = [r["request"] for r in tasks if r["suite"] == "long_labelled"]
    texts = {keys.wording(r["text"]) for r in train}

    def count(key):
        seen = {key(r["request"]) for r in train}
        return sum(key(q) in seen for q in layouts)

    return dict(
        training=len(train),
        layouts=len(layouts),
        shared_prompts=sum(keys.wording(t["text"]) in texts for t in tasks),
        shared_graphs=count(keys.graph_key),
        familiar_structures=count(measure10.structure),
        familiar_orders=count(keys.order),
    )


def run(jobs):
    require(b.digest(PRIOR) == PIN, "Changed Gen-10 wording baseline")
    tasks = list(inputs())
    require(len({r["text"] for r in tasks}) == len(tasks), "Repeated prompt")
    weights = bench11.weights()
    with ProcessPoolExecutor(jobs, initializer=b.worker) as pool:
        rows = list(pool.map(evaluate, tasks))
    require(bench11.weights() == weights, "Changed weights during evaluation")
    old = [r for r in rows if not r["suite"].startswith("long_")]
    for before, after in zip(json.loads(PRIOR.read_text())["rows"], old, strict=True):
        require(
            all(before[k] == after[k] for k in ("text", "request", "edit", "gen10")),
            "Changed Gen-10 rerun",
        )
    return dict(
        weights=weights,
        baseline=PIN,
        cases=CASES,
        inputs_sha256=b.fingerprint(tasks),
        overlap=overlap(),
        totals=summary(rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, sort_keys=True, allow_nan=False))
