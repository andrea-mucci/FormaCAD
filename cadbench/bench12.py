"""Rebuild the historical suites with Gen-12 and compare against pinned Gen-11 decisions."""

import argparse
from functools import cache
from pathlib import Path

from . import bench7, bench8, bench11, check8, gen12, model12
from .hybrid_native import require

__all__ = ["bench8", "check8", "evaluate", "model", "summary", "weights"]

base = bench7.base
BASELINE = base.b.ROOT / "results/gen11/scores.jsonl"
PIN = "0cf37685f430559fa0579daeed903a3e3e0b88ab0642a1206fdde23f37ed07cf"


@cache
def model():
    return gen12.load()


def weights():
    return bench11.weights() | {p.name: base.b.digest(p) for p in (model12.WEIGHTS, model12.SMALL)}


def evaluate(pair):
    task, previous = pair
    row = bench7.score_task(task, model(), "gen12", gen12.ROUTES, reuse_scores=False)
    require(
        all(row[k] == previous[k] for k in ("suite", "task", "id", "prompt")), "Mismatched case"
    )
    del row["gen6"]
    if "changed" in row:
        row["changed_since_gen6"] = row.pop("changed")
    return row | dict(gen11=previous["gen11"], previous_route=previous["route"])


def summary(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["suite"] + "/" + r["task"], []).append(r)
    return dict(
        n=len(rows),
        baseline=PIN,
        weights=weights(),
        gains=sum(r["gen12"]["passed"] and not r["gen11"]["passed"] for r in rows),
        losses=sum(r["gen11"]["passed"] and not r["gen12"]["passed"] for r in rows),
        reused=sum(r.get("reused", False) for r in rows),
        suites={
            k: dict(
                n=len(g),
                model12=sum(r["route"] == "model12" for r in g),
                **{v: base.prev.stats(g, v) for v in ("gen11", "gen12")},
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
    from . import bench12, resume10

    resume10.run(p.parse_args(), bench12)
