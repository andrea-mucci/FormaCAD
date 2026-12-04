"""Rebuild Gen-14 outputs against frozen language requests, including edited geometry."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
import sys
from . import bench14, gen13, gen14, wording8, wording9
from .hybrid_native import require

b = bench14.base.b
PINS = {
    "wording": "cc15d9b15ff3b6cac7d058d80baa496cb9421404837af753ab17809cd7ce184b",
    "language_combined": "e2c2e793e91d3f147878d0f5b17760657d175f3afb2bd703a01a2d68ef1b2bd5",
}
VERSIONS = ("gen13", "gen14", "reader14")


@cache
def parser(version):
    return gen13.load() if version == "gen13" else gen14.load(strict=version == "reader14")


def evaluate(group):
    q = group[0]["request"]
    edit = wording8.edits(q) if q else None
    refs = [wording8.oracle(q, e) for e in ({}, edit)] if q else None
    out = []
    for task in group:
        require(task["request"] == q, "Changed group target")
        row = {k: task[k] for k in ("suite", "text", "request", "pair") if k in task}
        row["edit"] = edit
        for v in VERSIONS:
            if v == "gen13" and v in task:
                require(edit == task["edit"], "Different published edit")
                row[v] = task[v]
            else:
                row[v] = wording8.score(parser(v), task["text"], q, edit, refs)
        out.append(row)
    return out


def run(name, jobs):
    fresh = name == "fresh"
    path = b.ROOT / (
        "results/gen14/language_inputs.json" if fresh else f"results/gen13/{name}.json"
    )
    pin = b.digest(path)
    require(fresh or pin == PINS[name], "Changed published baseline")
    data = json.loads(path.read_text())
    tasks = data if fresh else data["rows"]
    if fresh:
        tasks = [{k: r[k] for k in ("suite", "text", "request", "pair") if k in r} for r in tasks]
    require(tasks, "No evaluation rows")
    groups = {}
    for i, t in enumerate(tasks):
        key = b.fingerprint(t["request"]) if t["request"] else str(i)
        groups.setdefault(key, []).append(t)
    weights = bench14.weights()
    rows = []
    with ProcessPoolExecutor(jobs, initializer=b.worker) as pool:
        for batch in pool.map(evaluate, groups.values()):
            rows.extend(batch)
            if len(rows) % 20 == 0:
                print(len(rows), file=sys.stderr, flush=True)
    require(
        weights == bench14.weights() and b.digest(path) == pin, "Inputs changed during evaluation"
    )
    return dict(
        source=pin,
        baseline="rerun" if fresh else "published",
        weights=weights,
        totals=wording9.summary(rows, VERSIONS),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=[*PINS, "fresh"])
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    print(json.dumps(run(a.name, a.jobs), indent=2, sort_keys=True, allow_nan=False))
