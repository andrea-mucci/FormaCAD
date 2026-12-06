"""Compare fresh Gen-8 predictions with pinned Gen-7 decisions on earlier suites."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import hashlib
import json
from pathlib import Path

from . import bench7, gen8, model8
from .hybrid_native import require

base = bench7.base
BASELINE = base.b.ROOT / "results/gen7/scores.jsonl"
PIN = "c1bd2efa501c8522bcc5b2ebb8c93a9d53ecc3d58d038cf0386c958ac07d39d0"


@cache
def model():
    return gen8.load()


def evaluate(pair):
    task, previous = pair
    row = bench7.score_task(task, model(), "gen8", gen8.ROUTES, reuse_scores=False)
    require(
        all(row[k] == previous[k] for k in ("suite", "task", "id", "prompt")), "Mismatched case"
    )
    del row["gen6"]
    if "changed" in row:
        row["changed_since_gen6"] = row.pop("changed")
    return row | dict(gen7=previous["gen7"], previous_route=previous["route"])


def weights():
    return bench7.weights() | {model8.WEIGHTS.name: base.b.digest(model8.WEIGHTS)}


def summary(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["suite"] + "/" + r["task"], []).append(r)
    return dict(
        n=len(rows),
        baseline=PIN,
        weights=weights(),
        gains=sum(r["gen8"]["passed"] and not r["gen7"]["passed"] for r in rows),
        losses=sum(r["gen7"]["passed"] and not r["gen8"]["passed"] for r in rows),
        reused=sum(r.get("reused", False) for r in rows),
        suites={
            k: dict(
                n=len(g),
                model8=sum(r["route"] == "model8" for r in g),
                **{v: base.prev.stats(g, v) for v in ("gen7", "gen8")},
            )
            for k, g in sorted(groups.items())
        },
    )


def run(args):
    run_comparison(args, BASELINE, PIN, weights, evaluate, summary)


def run_comparison(args, baseline, pin, weights, evaluate, summary):
    require(base.b.digest(baseline) == pin, "Changed comparison baseline")
    tasks = list(zip(bench7.tasks(args.sources), base.b.read(baseline), strict=True))
    initial = weights()
    rows = [None] * len(tasks)
    order = sorted(range(len(tasks)), key=lambda i: tasks[i][1]["suite"] != "transfer")
    with ProcessPoolExecutor(args.jobs, initializer=base.b.worker) as pool:
        for n, (i, row) in enumerate(
            zip(order, pool.map(evaluate, [tasks[i] for i in order]), strict=True), 1
        ):
            rows[i] = row
            if n % 100 == 0:
                print(n, flush=True)
    data = "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in rows)
    report = summary(rows) | dict(scores_sha256=hashlib.sha256(data.encode()).hexdigest())
    require(initial == report["weights"], "Weights changed during evaluation")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in [
        ("scores.jsonl", data),
        ("summary.json", json.dumps(report, indent=2, sort_keys=True) + "\n"),
    ]:
        path = args.output / name
        if args.verify:
            require(path.read_text() == content, "Different " + name)
        else:
            with path.open("x") as f:
                f.write(content)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
