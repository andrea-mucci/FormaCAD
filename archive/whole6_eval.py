"""Measure full programs and edited solids with no earlier parser fallback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import torch
from . import whole6 as w, whole6_data as data, ops5_eval, ops5_data
from .design import build, compare_shapes
from .hybrid_data import worker
from .unified_geometry import compile_graph, oracle


def cases(initial):
    combos = {tuple(r["operations"]) for r in data.training(initial=initial)}
    for r in data.evaluation():
        assert tuple(r["operations"]) not in combos
        trace = dict(
            operations=r["operations"],
            copies={k: list(v) for k, v in zip(r["roles"], r["values"].values(), strict=True)},
        )
        yield "combinations", r["text"], w.lower(trace)["request"], trace
    for group in ops5_data.evaluation():
        text = ops5_eval.BASE + " " + " ".join(r["text"] + "." for r in group)
        yield "earlier", text, ops5_eval.request(dict(ops5_eval.reference(r) for r in group)), None


def geometry(pair):
    actual, edit = pair
    graph = compile_graph(actual | dict(edits=[edit]))
    return [
        bool(compare_shapes(build(graph, e or None)[0], oracle(actual, e))["ok"])
        for e in ({}, edit)
    ]


def evaluate(path, initial, jobs):
    torch.set_num_threads(1)
    rows = []
    trials = []
    for suite, text, expected, trace in cases(initial):
        row = dict(
            suite=suite, prompt=text, expected=expected, exact=False, nominal=False, edited=False
        )
        rows.append(row)
        if trace:
            row["target"] = trace
            words, vals = w.tokens(text)
            try:
                generated = w.generate(words, vals, path)
                row["raw_exact"] = all(generated[k] == v for k, v in trace.items())
            except ValueError:
                row["raw_exact"] = False
        try:
            a = w.predict(text, path)
        except ValueError as exc:
            row["error"] = str(exc)
            continue
        row.update(trace=a["trace"], exact=a["request"] == expected)
        if not row["exact"]:
            row["actual"] = a["request"]
            continue
        p = expected["parameters"]
        edit = {
            k: v * 0.95
            for k, v in p.items()
            if k in ("pitch_x", "pitch_y", "finish_size", "f1_width", "f1_diameter")
        }
        row["edit"] = edit
        trials.append((a["request"], edit))
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        for row, (nominal, edited) in zip(
            (r for r in rows if r["exact"]), pool.map(geometry, trials), strict=True
        ):
            row.update(nominal=nominal, edited=edited)
    totals = {}
    for suite in ("combinations", "earlier"):
        subset = [r for r in rows if r["suite"] == suite]
        totals[suite] = dict(
            n=len(subset),
            rejected=sum("error" in r for r in subset),
            **{k: sum(r[k] for r in subset) for k in ("exact", "nominal", "edited")},
        )
        if suite == "combinations":
            totals[suite]["raw_exact"] = sum(r["raw_exact"] for r in subset)
    print(totals, flush=True)
    return dict(
        initial=initial,
        weights_sha256=sha256(path.read_bytes()).hexdigest(),
        parameters=sum(p.numel() for p in w.load(path)[0].parameters()),
        totals=totals,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=w.WEIGHTS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--initial", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    report = evaluate(args.weights, args.initial, args.jobs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
