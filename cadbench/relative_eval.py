"""Evaluate paired CAD states, retaining invalid interpretations in every denominator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math

from .design import build, compare_shapes
from .fixtures import write_json, write_rows
from .hybrid_data import worker
from .hybrid_eval import read, rows
from .relative import DEMO, ROOT, WEIGHTS, compile_graph, oracle, export, load
from .relative_data import digest


def predict(row, parser):
    try:
        return parser.inspect(row["prompt"]), None
    except ValueError as exc:
        return None, str(exc)


def transfer(row, pred):
    names = [b["parameter"] for b in pred["bindings"]]
    mapping = dict(zip(row["bindings"], names, strict=True))
    return {mapping[k]: v for k, v in row["request"]["edits"][0].items()}


def score(task):
    row, pred, error = task
    r = row["request"]
    result = dict(
        id=row["id"],
        split=row["split"],
        prediction=pred,
        error=error,
        exact=False,
        nominal=False,
        edited=False,
        both=False,
    )
    refs = []
    graph = compile_graph(r)
    for patch in [{}, *r["edits"]]:
        ref = oracle(r, patch)
        if not compare_shapes(ref, build(graph, patch or None)[0])["ok"]:
            raise ValueError("target geometry disagreement")
        refs.append(ref)
    if pred is None:
        return result
    edit = transfer(row, pred)
    result["exact"] = (
        dict(pred["request"], edits=[edit]) == r
        and [b["parameter"] for b in pred["bindings"]] == row["bindings"]
    )
    for key, patch, ref in zip(("nominal", "edited"), ({}, edit), refs, strict=True):
        try:
            candidate = compile_graph(dict(pred["request"], edits=[patch] if patch else []))
            test = compare_shapes(ref, build(candidate, patch or None)[0])
            result[key] = test["ok"]
            if not test["ok"]:
                result[key + "_error"] = test["error"] or test["status"]
        except (ValueError, RuntimeError) as exc:
            result[key + "_error"] = str(exc)
    result["both"] = result["nominal"] and result["edited"]
    return result


def demo(parser, out):
    pred = parser.inspect(DEMO)
    expected = dict(
        parameters=dict(width=120, depth=80, thickness=8, diameter=7, x=15, y=12),
        pattern=dict(x_from="left", y_from="bottom", mirror="both"),
        edits=[],
    )
    if pred["request"] != expected:
        raise ValueError("demo recipe mismatch")
    request = dict(pred["request"], edits=[{"width": 140, "depth": 90}, {"x": 20}, {"diameter": 9}])
    export(request, out)
    write_json(out / "prediction.json", dict(prompt=DEMO, **pred))


def evaluate(root, jobs):
    for name, h in read(root / "training.json")["hashes"].items():
        if digest(root / name) != h:
            raise ValueError("changed input " + name)
    parser = load(root / "relative.pt")
    trials = rows(root / "trials.jsonl")
    known = {tuple(r["words"]) for r in rows(root / "examples.jsonl")}
    if any(tuple(r["words"]) in known for r in trials):
        raise ValueError("overlapping wording")
    tasks = [(r, *predict(r, parser)) for r in trials]
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        scores = list(pool.map(score, tasks))
    write_rows(root / "scores.jsonl", scores)
    groups = {}
    for name in ("order", "wording"):
        g = [r for r in scores if r["split"] == name]
        clean = [r for r in g if r["prediction"] and not r["prediction"]["warnings"]]
        groups[name] = dict(
            total=len(g),
            compiled=sum(r["prediction"] is not None for r in g),
            no_warning=len(clean),
            correct_no_warning=sum(r["both"] for r in clean),
            **{k: sum(r[k] for r in g) for k in ("exact", "nominal", "edited", "both")},
        )
    write_json(
        root / "summary.json",
        dict(
            groups=groups,
            source_states=len(scores) * 2,
            scores_sha256=digest(root / "scores.jsonl"),
        ),
    )
    print(groups, flush=True)
    demo(parser, root / "demo")


def replay():
    root = ROOT / "results/relative"
    report = read(root / "training.json")
    if (
        digest(WEIGHTS) != report["hashes"]["relative.pt"]
        or digest(root / "trials.jsonl") != report["hashes"]["trials.jsonl"]
        or digest(root / "scores.jsonl") != read(root / "summary.json")["scores_sha256"]
    ):
        raise ValueError("changed release")
    parser = load()
    scores = rows(root / "scores.jsonl")
    for row, s in zip(rows(root / "trials.jsonl"), scores, strict=True):
        pred, error = predict(row, parser)
        saved = s["prediction"]
        if (
            pred is not None
            and saved is not None
            and not math.isclose(pred.pop("score"), saved.pop("score"), abs_tol=1e-5)
        ):
            raise ValueError("score drift")
        if pred != saved or error != s["error"] or row["id"] != s["id"]:
            raise ValueError("prediction drift")
    print(f"Replayed {len(scores)} relative placement predictions without rebuilding geometry.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/relative"))
    p.add_argument("--jobs", type=int, choices=range(1, 13), default=2)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    if a.replay:
        replay()
    else:
        evaluate(a.run, a.jobs)
