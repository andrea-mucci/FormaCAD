"""Replay refused edits and compare grid search orders on longer, unseen plates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter

from . import dialog11, repair11, repair11_eval, repair12, repair12_data
from .hybrid_native import graph_digest, require

METHODS = ("gen11", "boxes", "learned")


def review(case, index):
    q = case["request"]
    text = case.get("text") or f"set parameter {case['key']} to {case['target']} mm"
    state = dialog11.turn(dialog11.start(q), text)
    require(
        state["status"] == "refused" and state["request"] == q, "Expected an unchanged refusal."
    )
    before = deepcopy(state)
    row = dict(case=case, text=text)
    times = {}
    # Rotate the timing order across requests to reduce shared cache bias.
    j = index % len(METHODS)
    for name in METHODS[j:] + METHODS[:j]:
        start = perf_counter()
        args = (state, case["tolerance"], case["step"])
        report = (
            repair11.suggest(*args) if name == "gen11" else repair12.suggest(*args, method=name)
        )
        times[name] = perf_counter() - start
        choices = report["choices"]
        attempts = report["attempts"]
        values = [v["value_mm"] for v in choices]
        require(values == [v["value_mm"] for v in attempts if v["ok"]], "Unverified suggestion.")
        require(state == before, "Search altered the reviewed state.")
        first = bool(choices) and abs(choices[0]["delta_mm"]) == abs(
            attempts[0]["value_mm"] - report["requested_mm"]
        )
        row[name] = dict(
            values=values,
            checks=len(attempts),
            first=first,
            solid_pairs=sum(len(v["checked"]) for v in attempts),
            certified=report.get("nearest_certified", bool(choices)),
            distance_mm=abs(choices[0]["delta_mm"]) if choices else None,
            tried_mm=[v["value_mm"] for v in attempts],
        )
        if name == "learned":
            row[name]["scores"] = [v["score"] for v in attempts]
            row[name]["grid_points"] = report["grid_points"]
            for k in range(1, len(choices) + 1):
                applied = repair12.apply(state, report, k)
                require(
                    dialog11.turn(applied, "undo")["request"] == q,
                    "Undo lost the reviewed request.",
                )
    exact = row["gen11"]["values"]
    if "expected" in case:
        require(case["expected"] == exact, "Changed Gen-11 reference.")
    for name in METHODS:
        outcome = row[name]
        require(bool(outcome["values"]) == bool(exact), "Search lost a feasible grid.")
        require(not outcome["certified"] or outcome["values"] == exact, "Invalid certificate.")
        if not outcome["values"]:
            require(outcome["checks"] == row["learned"]["grid_points"], "Incomplete fallback scan.")
    return row, times


def evaluate(pair):
    i, case = pair
    return review(case, i)


def summary(rows):
    totals = {}
    for name in METHODS:
        available = [r for r in rows if r[name]["values"]]
        totals[name] = dict(
            found=len(available),
            none=len(rows) - len(available),
            first_radius=sum(r[name]["first"] for r in rows),
            nearest=sum(r[name]["values"] == r["gen11"]["values"] for r in available),
            certified=sum(r[name]["certified"] for r in rows),
            max_extra_mm=max(
                (r[name]["distance_mm"] - r["gen11"]["distance_mm"] for r in available), default=0
            ),
            verified_choices=sum(len(r[name]["values"]) for r in rows),
            candidate_checks=sum(r[name]["checks"] for r in rows),
            matched_solid_pairs=sum(r[name]["solid_pairs"] for r in rows),
        )
    return dict(n=len(rows), **totals)


def development():
    for name, q, text, tol, step, expected in repair11_eval.cases():
        yield dict(family=name, request=q, text=text, tolerance=tol, step=step, expected=expected)


def run(jobs, timings=None):
    train = {graph_digest(c["request"]) for c in repair12_data.cases(True)}
    test = list(repair12_data.cases(False))
    diagonal = list(repair12_data.diagonal())
    ids = {graph_digest(c["request"]) for c in test + diagonal}
    require(
        len(ids) == len(test) + len(diagonal) and not ids.intersection(train),
        "Repeated evaluation graph.",
    )
    _, training, weights = repair12.load()
    result = dict(weights_sha256=weights, training=training)
    elapsed = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name, cases in (
            ("development", list(development())),
            ("held_out", test),
            ("diagonal", diagonal),
        ):
            records = []
            for record in pool.map(evaluate, enumerate(cases)):
                records.append(record)
                if len(records) % 8 == 0:
                    print(name, len(records), "of", len(cases), file=sys.stderr, flush=True)
            rows = [r for r, _ in records]
            elapsed[name] = [t for _, t in records]
            result[name] = dict(totals=summary(rows), rows=rows)
            print(name, result[name]["totals"], file=sys.stderr, flush=True)
    if timings:
        timings.write_text(json.dumps(elapsed, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--timings", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.jobs, args.timings), indent=2, sort_keys=True, allow_nan=False))
