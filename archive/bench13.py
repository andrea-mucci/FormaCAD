"""Rebuild the historical suites with Gen-13 and compare against pinned Gen-12 decisions."""

import argparse
from functools import cache
from pathlib import Path

from . import bench7, bench8, bench12, check8, gen13, model13
from .hybrid_native import require

__all__ = ["bench8", "check8", "evaluate", "model", "summary", "weights"]

base = bench7.base
BASELINE = base.b.ROOT / "results/gen12/scores.jsonl"
PIN = "ad2fc770ca2aa53c67a7fa177c7c642253d647a783855e4e16d8593a0bf19eb5"


@cache
def model():
    return gen13.load()


def weights():
    return bench12.weights() | {p.name: base.b.digest(p) for p in (model13.WEIGHTS,)}


def evaluate(pair):
    task, previous = pair
    row = bench7.score_task(task, model(), "gen13", gen13.ROUTES, reuse_scores=False)
    require(
        all(row[k] == previous[k] for k in ("suite", "task", "id", "prompt")), "Mismatched case"
    )
    del row["gen6"]
    if "changed" in row:
        row["changed_since_gen6"] = row.pop("changed")
    return row | dict(gen12=previous["gen12"], previous_route=previous["route"])


def summary(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["suite"] + "/" + r["task"], []).append(r)
    return dict(
        n=len(rows),
        baseline=PIN,
        weights=weights(),
        gains=sum(r["gen13"]["passed"] and not r["gen12"]["passed"] for r in rows),
        losses=sum(r["gen12"]["passed"] and not r["gen13"]["passed"] for r in rows),
        reused=sum(r.get("reused", False) for r in rows),
        suites={
            k: dict(
                n=len(g),
                model13=sum(r["route"] == "model13" for r in g),
                **{v: base.prev.stats(g, v) for v in ("gen12", "gen13")},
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
    from . import bench13, resume10

    resume10.run(p.parse_args(), bench13)
