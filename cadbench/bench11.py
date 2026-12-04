"""Rebuild the historical suites with Gen-11 and compare against pinned Gen-10 decisions."""

import argparse
from functools import cache
from pathlib import Path

from . import bench7, bench8, bench10, check8, gen11, model11
from .hybrid_native import require

__all__ = ["bench8", "check8", "evaluate", "model", "summary", "weights"]

base = bench7.base
BASELINE = base.b.ROOT / "results/gen10/scores.jsonl"
PIN = "50b3afbdacff3d8187797e9f32be7eb0fe5c6b9beaba6f68d5cd89294e7c6385"


@cache
def model():
    return gen11.load()


def weights():
    return bench10.weights() | {p.name: base.b.digest(p) for p in (model11.WEIGHTS, model11.SMALL)}


def evaluate(pair):
    task, previous = pair
    row = bench7.score_task(task, model(), "gen11", gen11.ROUTES, reuse_scores=False)
    require(
        all(row[k] == previous[k] for k in ("suite", "task", "id", "prompt")), "Mismatched case"
    )
    del row["gen6"]
    if "changed" in row:
        row["changed_since_gen6"] = row.pop("changed")
    return row | dict(gen10=previous["gen10"], previous_route=previous["route"])


def summary(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["suite"] + "/" + r["task"], []).append(r)
    return dict(
        n=len(rows),
        baseline=PIN,
        weights=weights(),
        gains=sum(r["gen11"]["passed"] and not r["gen10"]["passed"] for r in rows),
        losses=sum(r["gen10"]["passed"] and not r["gen11"]["passed"] for r in rows),
        reused=sum(r.get("reused", False) for r in rows),
        suites={
            k: dict(
                n=len(g),
                model11=sum(r["route"] == "model11" for r in g),
                **{v: base.prev.stats(g, v) for v in ("gen10", "gen11")},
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
    from . import bench11, resume10

    resume10.run(p.parse_args(), bench11)
