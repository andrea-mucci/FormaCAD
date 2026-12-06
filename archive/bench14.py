"""Rebuild the historical suites with Gen-14 and compare against pinned Gen-13 decisions."""

import argparse
from functools import cache
from pathlib import Path

from . import advanced14, bench7, bench8, bench13, check8, gen14, model14
from .hybrid_native import require

__all__ = ["bench8", "check8", "evaluate", "model", "summary", "weights"]

base = bench7.base
BASELINE = base.b.ROOT / "results/gen13/scores.jsonl"
PIN = "29c67ff977a94555f1a9d3d5ef31c2bb0b18e5b46a929bcd45213a90fda5f888"


@cache
def model():
    return gen14.load()


def weights():
    return bench13.weights() | {
        p.name: base.b.digest(p) for p in (model14.WEIGHTS, advanced14.WEIGHTS)
    }


def evaluate(pair):
    task, previous = pair
    row = bench7.score_task(task, model(), "gen14", gen14.ROUTES, reuse_scores=False)
    require(
        all(row[k] == previous[k] for k in ("suite", "task", "id", "prompt")), "Mismatched case"
    )
    del row["gen6"]
    if "changed" in row:
        row["changed_since_gen6"] = row.pop("changed")
    return row | dict(gen13=previous["gen13"], previous_route=previous["route"])


def summary(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["suite"] + "/" + r["task"], []).append(r)
    return dict(
        n=len(rows),
        baseline=PIN,
        weights=weights(),
        gains=sum(r["gen14"]["passed"] and not r["gen13"]["passed"] for r in rows),
        losses=sum(r["gen13"]["passed"] and not r["gen14"]["passed"] for r in rows),
        reused=sum(r.get("reused", False) for r in rows),
        suites={
            k: dict(
                n=len(g),
                model14=sum(r["route"] == "model14" for r in g),
                **{v: base.prev.stats(g, v) for v in ("gen13", "gen14")},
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
    p.add_argument("--cache", type=Path, required=True)
    from . import bench14, resume10

    resume10.run(p.parse_args(), bench14)
