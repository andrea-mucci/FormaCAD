"""Check paired geometry, links and the complete prediction denominator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .design import build, compare_shapes
from .fixtures import write_rows, write_json
from .hybrid_data import worker
from .machining import compile_graph, export, oracle
from .phase1 import read_shape
from .seat import ROOT, WEIGHTS, DEMO, load, parse
from .seat_data import digest, trials


def infer(model, r):
    try:
        return model.inspect(r["prompt"]), None
    except ValueError as exc:
        return None, str(exc)


def score(task):
    row, pred, error = task
    req = row["request"]
    graph = compile_graph(req)
    refs = []
    for patch in [{}, *req["edits"]]:
        ref = oracle(req, patch)
        if not compare_shapes(ref, build(graph, patch or None)[0])["ok"]:
            raise ValueError("inconsistent reference " + row["id"])
        refs.append(ref)
    if compare_shapes(*refs)["status"] != "fail":
        raise ValueError("ineffective edit")
    result = dict(
        id=row["id"],
        split=row["split"],
        shared=row["shared"],
        prediction=pred,
        error=error,
        exact=False,
        nominal=False,
        edited=False,
        both=False,
    )
    if pred is None:
        return result
    keys = [b["parameter"] for b in pred["bindings"]]
    key, value = next(iter(req["edits"][0].items()))
    candidate = pred["request"]
    edit = {keys[row["bindings"].index(key)]: value}
    result["exact"] = dict(candidate, edits=[edit]) == req and keys == row["bindings"]
    for label, patch, ref in zip(("nominal", "edited"), ({}, edit), refs, strict=True):
        try:
            g = compile_graph(dict(candidate, edits=[patch] if patch else []))
            actual = build(g, patch or None)[0]
            test = compare_shapes(ref, actual)
            result[label] = test["ok"]
            if not test["ok"]:
                result[label + "_error"] = test["error"] or test["status"]
        except (ValueError, RuntimeError) as exc:
            result[label + "_error"] = str(exc)
    result["both"] = result["nominal"] and result["edited"]
    return result


def demo(model, out):
    pred = model.inspect(DEMO)
    target = dict(
        parameters=dict(
            width=120,
            depth=80,
            thickness=14,
            h1_x=-28,
            h1_y=12,
            h1_diameter=6,
            h1_mouth=13,
            h1_recess=4,
            h2_x=25,
            h2_y=-10,
        ),
        holes=[
            dict(
                kind="counterbore",
                x="h1_x",
                y="h1_y",
                diameter="h1_diameter",
                mouth="h1_mouth",
                recess="h1_recess",
            ),
            dict(kind="countersink", x="h2_x", y="h2_y", diameter="h1_diameter", mouth="h1_mouth"),
        ],
        edits=[],
    )
    if pred["request"] != target:
        raise ValueError("demo mismatch")
    req = dict(pred["request"], edits=[{"h1_diameter": 8}, {"h1_mouth": 15}, {"h1_recess": 6}])
    export(req, out)
    for filename, edit in zip(
        ("part.step", "edit-0.step", "edit-1.step", "edit-2.step"), [{}, *req["edits"]], strict=True
    ):
        if not compare_shapes(oracle(target, edit), read_shape(out / filename))["ok"]:
            raise ValueError("demo STEP mismatch")
    write_json(out / "prediction.json", dict(prompt=DEMO, **pred))


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def evaluate(root, jobs):
    report = json.loads((root / "training.json").read_text())
    if any(digest(root / k) != v for k, v in report["hashes"].items()):
        raise ValueError("changed artifacts")
    model = load(root / "seat.pt")
    clauses = rows(root / "clauses.jsonl")
    known = {tuple(r["words"]) for r in clauses}
    orders = {(r["kind"], tuple(r["fields"])) for r in clauses}
    tasks = []
    for r in rows(root / "trials.jsonl"):
        offset = 0
        number = 0
        for words, mentions in parse(r["prompt"]):
            if tuple(words) in known:
                raise ValueError("clause overlap")
            keys = r["bindings"][offset : offset + len(mentions)]
            offset += len(mentions)
            if "_" not in keys[0]:
                kind = "plate"
            else:
                hole = r["request"]["holes"][number]
                number += 1
                kind = (
                    "counterbore"
                    if hole["kind"] == "counterbore"
                    else "taper"
                    if "recess" in hole
                    else "right_angle"
                )
            if r["split"] == "order" and (kind, tuple(k.split("_")[-1] for k in keys)) in orders:
                raise ValueError("field order overlap")
        tasks.append((r, *infer(model, r)))
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        scored = list(pool.map(score, tasks))
    write_rows(root / "scores.jsonl", scored)
    groups = {}
    for split in ("order", "wording"):
        for suffix, shared in [("", None), ("_shared", True), ("_independent", False)]:
            g = [
                s
                for s in scored
                if s["split"] == split and (shared is None or s["shared"] == shared)
            ]
            quiet = [s for s in g if s["prediction"] and not s["prediction"]["warnings"]]
            groups[split + suffix] = dict(
                total=len(g),
                compiled=sum(s["prediction"] is not None for s in g),
                no_warning=len(quiet),
                correct_no_warning=sum(s["both"] for s in quiet),
                **{k: sum(s[k] for s in g) for k in ("nominal", "edited", "both", "exact")},
            )
    write_json(
        root / "summary.json",
        dict(groups=groups, states=2 * len(scored), scores_sha256=digest(root / "scores.jsonl")),
    )
    print(groups, flush=True)
    demo(model, root / "demo")


def replay():
    root = ROOT / "results/seat"
    hashes = json.loads((root / "training.json").read_text())["hashes"]
    if (
        digest(WEIGHTS) != hashes["seat.pt"]
        or digest(root / "trials.jsonl") != hashes["trials.jsonl"]
        or digest(root / "scores.jsonl")
        != json.loads((root / "summary.json").read_text())["scores_sha256"]
    ):
        raise ValueError("artifact mismatch")
    model = load()
    n = 0
    for r, expected, s in zip(
        trials(), rows(root / "trials.jsonl"), rows(root / "scores.jsonl"), strict=True
    ):
        pred, error = infer(model, r)

        def stable(p):
            return {k: v for k, v in p.items() if k != "score"} if p else None

        if (
            r != expected
            or s["id"] != r["id"]
            or stable(pred) != stable(s["prediction"])
            or error != s["error"]
        ):
            raise ValueError("replay mismatch " + r["id"])
        n += 1
    print(f"Replayed {n} machining decisions. Geometry was not recomputed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/seat"))
    p.add_argument("--jobs", type=int, choices=range(1, 13), default=2)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    if a.replay:
        replay()
    else:
        evaluate(a.run, a.jobs)
