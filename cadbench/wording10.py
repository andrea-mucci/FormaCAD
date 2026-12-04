"""Repeat the Gen-9 wording run and compare paired measurement descriptions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from pathlib import Path

from . import bench10, gen9, gen10, measure10_cases, wording8, wording9
from .hybrid_native import require

b = bench10.base.b
PRIOR = b.ROOT / "results/gen9/wording9.json"
PIN = "15c894ebba613120e3a3dae17cb6ea7c3347bdf77d5a8ef17cb8c675e62bea88"
CASES = "09bb4e40ea74cae92576e5d0dcebea626c3611044c660ae177aaa08b47b9a19d"
VERSIONS = ("gen9", "gen10", "isolated")


@cache
def model(version):
    return gen9.load() if version == "gen9" else gen10.load(strict=version == "isolated")


def evaluate(case):
    q = case["request"]
    edit = wording8.edits(q) if q else None
    refs = [wording8.oracle(q, e) for e in ({}, edit)] if q else None
    return (
        case
        | dict(edit=edit)
        | {v: wording8.score(model(v), case["text"], q, edit, refs) for v in VERSIONS}
    )


def paired(rows):
    layouts = {}
    for r in rows:
        if r["suite"].startswith("measure_"):
            group = layouts.setdefault(r["layout"], {})
            style = r["suite"].removeprefix("measure_")
            require(style not in group, "Duplicate measurement variant")
            group[style] = r
    for g in layouts.values():
        require(
            set(g) == {"metric", "mixed", "prose", "control"}
            and g["control"]["request"] is None
            and g["metric"]["request"] == g["mixed"]["request"] == g["prose"]["request"],
            "Incomplete or inconsistent measurement pair",
        )

    def count(v, *styles):
        return sum(all(g[s][v]["ok"] for s in styles) for g in layouts.values())

    return dict(
        n=len(layouts),
        **{
            v: dict(
                both_units=count(v, "metric", "mixed"),
                mixed_and_control=count(v, "mixed", "control"),
                all_four=count(v, "metric", "mixed", "prose", "control"),
            )
            for v in VERSIONS
        },
    )


def inputs():
    require(b.digest(Path(measure10_cases.__file__)) == CASES, "Changed measurement probes")
    yield from wording9.inputs()
    yield from measure10_cases.inputs()


def run(jobs):
    require(b.digest(PRIOR) == PIN, "Changed Gen-9 wording baseline")
    tasks = list(inputs())
    require(len({r["text"] for r in tasks}) == len(tasks), "Repeated prompt")
    weights = bench10.weights()
    with ProcessPoolExecutor(jobs, initializer=b.worker) as pool:
        rows = list(pool.map(evaluate, tasks))
    require(bench10.weights() == weights, "Changed weights during evaluation")
    old = [r for r in rows if not r["suite"].startswith("measure_")]
    for before, after in zip(json.loads(PRIOR.read_text())["rows"], old, strict=True):
        require(
            all(before[k] == after[k] for k in ("text", "request", "edit", "gen9")),
            "Changed Gen-9 rerun",
        )
    return dict(
        weights=weights,
        baseline=PIN,
        cases=CASES,
        inputs_sha256=b.fingerprint(tasks),
        totals=wording9.summary(rows, VERSIONS),
        paired=paired(rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, sort_keys=True, allow_nan=False))
