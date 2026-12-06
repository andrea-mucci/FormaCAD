"""Rebuild the historical suites with Gen-9 and compare against pinned Gen-8 decisions."""

import argparse
from functools import cache
import json
from pathlib import Path

from . import bench7, bench8, check8, gen9, model9
from .hybrid_native import require

base = bench7.base
BASELINE = base.b.ROOT / "results/gen8/scores.jsonl"
PIN = "2d587026f4683aa55aeb4044a9296c30c7b3fd6be4ceb772d7b1e9d4109c7cbb"


@cache
def model():
    return gen9.load()


def weights():
    return bench8.weights() | {model9.WEIGHTS.name: base.b.digest(model9.WEIGHTS)}


def evaluate(pair):
    task, previous = pair
    row = bench7.score_task(task, model(), "gen9", gen9.ROUTES, reuse_scores=False)
    require(
        all(row[k] == previous[k] for k in ("suite", "task", "id", "prompt")), "Mismatched case"
    )
    del row["gen6"]
    if "changed" in row:
        row["changed_since_gen6"] = row.pop("changed")
    return row | dict(gen8=previous["gen8"], previous_route=previous["route"])


def summary(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["suite"] + "/" + r["task"], []).append(r)
    return dict(
        n=len(rows),
        baseline=PIN,
        weights=weights(),
        gains=sum(r["gen9"]["passed"] and not r["gen8"]["passed"] for r in rows),
        losses=sum(r["gen8"]["passed"] and not r["gen9"]["passed"] for r in rows),
        reused=sum(r.get("reused", False) for r in rows),
        suites={
            k: dict(
                n=len(g),
                model9=sum(r["route"] == "model9" for r in g),
                **{v: base.prev.stats(g, v) for v in ("gen8", "gen9")},
            )
            for k, g in sorted(groups.items())
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    bench8.run_comparison(args, BASELINE, PIN, weights, evaluate, summary)
    checks = json.dumps(check8.run(model()), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = args.output / "check.json"
    if args.verify:
        require(path.read_text() == checks, "Different development checks")
    else:
        with path.open("x") as f:
            f.write(checks)
