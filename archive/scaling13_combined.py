"""Compare complete Gen-12 and Gen-13 parsers on identical post-freeze prompts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
import sys
from pathlib import Path

from . import bench13, gen12, gen13, scaling12, wording8, wording9
from .hybrid_native import require

OUT = Path(__file__).resolve().parents[1] / "results/gen13"
VERSIONS = ("gen12", "gen13")


@cache
def parsers():
    return {"gen12": gen12.load(), "gen13": gen13.load()}


def evaluate(group):
    target = group[0]["request"]
    require(target and all(row["request"] in (None, target) for row in group), "Mismatched pair")
    edit = wording8.edits(target)
    refs = [wording8.oracle(target, e) for e in ({}, edit)]
    results = []
    for row in group:
        q = row["request"]
        result = row | dict(edit=edit if q else None)
        for version, parser in parsers().items():
            score = wording8.score(parser, row["text"], q, result["edit"], refs if q else None)
            score.setdefault("route", None)
            result[version] = score
        results.append(result)
    return results


def inputs(paths):
    for path in paths:
        for row in json.loads(path.read_text())["rows"]:
            if "previous_index" in row:
                continue
            yield {k: row[k] for k in ("suite", "pair", "text", "request", "reason") if k in row}


def hashes(paths):
    return {p.name: scaling12.digest(p) for p in paths}


def run(jobs):
    paths = [OUT / "language.json", OUT / "language_free.json"]
    routing = [Path(m.__file__) for m in (gen12, gen13)]
    source = hashes(paths + routing)
    weights = bench13.weights()
    tasks = list(inputs(paths))
    require(
        len(tasks) == 188, "Expected 120 generated prompts, 60 controls and 8 free descriptions"
    )
    groups = {}
    for task in tasks:
        groups.setdefault(task["pair"], []).append(task)
    require(len(groups) == 64, "Missing target pairs")
    rows = []
    with ProcessPoolExecutor(jobs, initializer=bench13.base.b.worker) as pool:
        for i, batch in enumerate(pool.map(evaluate, groups.values()), 1):
            rows.extend(batch)
            if i % 8 == 0:
                print(f"Checked {i}/{len(groups)} pairs", file=sys.stderr, flush=True)
    require(
        source == hashes(paths + routing) and weights == bench13.weights(),
        "Inputs, routing or weights changed during comparison",
    )
    return dict(
        criterion="Both complete parsers see identical text. Verified means exact named graph and passing nominal and edited OCCT comparisons. Asking or refusing passes only on invalid controls.",
        source=source,
        weights=weights,
        totals=wording9.summary(rows, VERSIONS),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), sort_keys=True, indent=2, allow_nan=False))
