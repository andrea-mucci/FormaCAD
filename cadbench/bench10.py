"""Rebuild the historical suites with Gen-10 and compare against pinned Gen-9 decisions."""

import argparse
from functools import cache
import json
from pathlib import Path

from . import bench7, bench8, bench9, check8, gen10, model10
from .hybrid_native import require

base = bench7.base
BASELINE = base.b.ROOT / "results/gen9/scores.jsonl"
PIN = "44d51676612d7dcd276e6d1127efa919653f7c3ae65b1916ec56401177343f4d"


@cache
def model():
    return gen10.load()


def weights():
    return bench9.weights() | {model10.WEIGHTS.name: base.b.digest(model10.WEIGHTS)}


def evaluate(pair):
    task, previous = pair
    row = bench7.score_task(task, model(), "gen10", gen10.ROUTES, reuse_scores=False)
    require(
        all(row[k] == previous[k] for k in ("suite", "task", "id", "prompt")), "Mismatched case"
    )
    del row["gen6"]
    if "changed" in row:
        row["changed_since_gen6"] = row.pop("changed")
    return row | dict(gen9=previous["gen9"], previous_route=previous["route"])


def summary(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["suite"] + "/" + r["task"], []).append(r)
    return dict(
        n=len(rows),
        baseline=PIN,
        weights=weights(),
        gains=sum(r["gen10"]["passed"] and not r["gen9"]["passed"] for r in rows),
        losses=sum(r["gen9"]["passed"] and not r["gen10"]["passed"] for r in rows),
        reused=sum(r.get("reused", False) for r in rows),
        suites={
            k: dict(
                n=len(g),
                model10=sum(r["route"] == "model10" for r in g),
                **{v: base.prev.stats(g, v) for v in ("gen9", "gen10")},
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
