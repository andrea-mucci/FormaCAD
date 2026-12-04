"""Score every placement trial before and after moving the same source measurement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .design import build, compare_shapes
from .fixtures import write_json, write_rows
from .hybrid_data import worker
from .phase1 import read_shape
from .placement import compile_graph, export, oracle
from .position import DEMO, ROOT, WEIGHTS, load, parse
from .position_data import digest


def transfer(row, pred):
    # Move the parameter attached to the edited mention, even if the model
    # gave that mention a different meaning. Never repair it using the target.
    source, value = next(iter(row["request"]["edits"][0].items()))
    mention = row["bindings"].index(source)
    key = pred["bindings"][mention]["parameter"]
    return dict(pred["request"], edits=[{key: value}])


def score(task):
    row, pred, error = task
    target = row["request"]
    graph = compile_graph(target)
    refs = []
    for patch in [{}, *target["edits"]]:
        ref = oracle(target, patch)
        if not compare_shapes(ref, build(graph, patch or None)[0])["ok"]:
            raise ValueError("reference construction mismatch " + row["id"])
        refs.append(ref)
    if compare_shapes(*refs)["status"] != "fail":
        raise ValueError("ineffective target edit")
    result = dict(
        **row, prediction=pred, error=error, exact=False, nominal=False, edited=False, both=False
    )
    if pred is None:
        return result
    candidate = transfer(row, pred)
    result["exact"] = (
        candidate == target and [b["parameter"] for b in pred["bindings"]] == row["bindings"]
    )
    for key, patch, ref in zip(("nominal", "edited"), [{}, *candidate["edits"]], refs, strict=True):
        try:
            actual = build(
                compile_graph(dict(candidate, edits=[patch] if patch else [])), patch or None
            )[0]
            check = compare_shapes(ref, actual)
            result[key] = check["ok"]
            if not check["ok"]:
                result[key + "_error"] = check["error"] or check["status"]
        except (ValueError, RuntimeError) as exc:
            result[key + "_error"] = str(exc)
    result["both"] = result["nominal"] and result["edited"]
    return result


def demo(predictor, out):
    pred = predictor.inspect(DEMO)
    req = dict(pred["request"], edits=[{"f1_x": -20}, {"f2_y": -18}])
    target = dict(
        parameters=dict(
            width=120,
            depth=80,
            thickness=8,
            f1_x=-28,
            f1_y=12,
            f1_diameter=9,
            f2_x=25,
            f2_y=-10,
            f2_length=24,
            f2_width=7,
        ),
        openings=[
            dict(kind="hole", diameter="f1_diameter", x="f1_x", y="f1_y"),
            dict(kind="slot_x", length="f2_length", width="f2_width", x="f2_x", y="f2_y"),
        ],
        edits=[{"f1_x": -20}, {"f2_y": -18}],
    )
    if req != target:
        raise ValueError("demo interpretation mismatch")
    export(req, out)
    for name, edit in zip(
        ("part.step", "edit-0.step", "edit-1.step"), [{}, *target["edits"]], strict=True
    ):
        if not compare_shapes(oracle(target, edit), read_shape(out / name))["ok"]:
            raise ValueError("demo STEP mismatch")
    write_json(out / "prediction.json", dict(prompt=DEMO, **pred))


def evaluate(root, jobs):
    report = json.loads((root / "training.json").read_text())
    for name, expected in report["hashes"].items():
        if digest(root / name) != expected:
            raise ValueError("changed input " + name)
    predictor = load(root / "position.pt")
    clauses = list(map(json.loads, (root / "clauses.jsonl").read_text().splitlines()))
    texts = {tuple(r["words"]) for r in clauses}
    orders = {(r["kind"], tuple(r["fields"])) for r in clauses}
    tasks = []
    for row in map(json.loads, (root / "trials.jsonl").read_text().splitlines()):
        start = 0
        for words, measures in parse(row["prompt"]):
            if tuple(words) in texts:
                raise ValueError("clause overlap")
            names = row["bindings"][start : start + len(measures)]
            start += len(names)
            if row["split"] == "order":
                kind = (
                    "plate"
                    if "_" not in names[0]
                    else row["request"]["openings"][int(names[0][1]) - 1]["kind"]
                )
                if (kind, tuple(n.split("_")[-1] for n in names)) in orders:
                    raise ValueError("field order overlap")
        try:
            pred = predictor.inspect(row["prompt"])
            tasks.append((row, pred, None))
        except ValueError as exc:
            tasks.append((row, None, str(exc)))
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        scores = list(pool.map(score, tasks))
    write_rows(root / "scores.jsonl", scores)
    groups = {}
    for split in ("order", "wording"):
        group = [r for r in scores if r["split"] == split]
        groups[split] = dict(
            total=len(group),
            compiled=sum(r["prediction"] is not None for r in group),
            warnings=sum(bool(r["prediction"] and r["prediction"]["warnings"]) for r in group),
            **{key: sum(r[key] for r in group) for key in ("exact", "nominal", "edited", "both")},
        )
    write_json(
        root / "summary.json",
        dict(
            groups=groups,
            source_states=2 * len(scores),
            scores_sha256=digest(root / "scores.jsonl"),
        ),
    )
    print(groups, flush=True)
    demo(predictor, root / "demo")


def replay():
    root = ROOT / "results/position"
    report = json.loads((root / "training.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    if (
        digest(WEIGHTS) != report["hashes"]["position.pt"]
        or digest(root / "scores.jsonl") != summary["scores_sha256"]
    ):
        raise ValueError("changed checkpoint or trial records")
    from .position_data import trials

    predictor = load()
    count = 0
    for row, record in zip(
        trials(), map(json.loads, (root / "scores.jsonl").read_text().splitlines()), strict=True
    ):
        if any(record[k] != v for k, v in row.items()):
            raise ValueError("changed trial")
        try:
            actual = predictor.inspect(row["prompt"])
        except ValueError as exc:
            if record["prediction"] is not None or str(exc) != record["error"]:
                raise ValueError("changed rejection") from exc
        else:
            prior = record["prediction"]
            if prior is None or any(
                actual[k] != prior[k] for k in ("request", "bindings", "warnings", "kinds")
            ):
                raise ValueError("changed prediction")
        count += 1
    print(f"Replayed {count} placement decisions. Geometry was not recomputed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/position"))
    p.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    p.add_argument(
        "--replay",
        action="store_true",
        help="check distributed weights against published decisions",
    )
    a = p.parse_args()
    if a.replay:
        replay()
    else:
        evaluate(a.run, a.jobs)
