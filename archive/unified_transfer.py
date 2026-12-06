"""Compare the unified parser with recorded specialists on unmodified historical prompts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

from . import machining, placement, relative, unified
from .design import build, compare_shapes
from .fixtures import write_rows, write_json
from .hybrid_data import worker
from .hybrid_eval import rows
from .hybrid_native import require
from .unified_geometry import compile_graph

ROOT = unified.ROOT / "results"
FROZEN = {
    "position-plus/scores": "8654ffe16c255950380807e7d0f31a6b22d5266d1884df6bed78c97e7ee694ca",
    "seat/scores": "c3e7d19a03beff7c1db144ced5f01b539df736948852b93f44bec3a22667f32b",
    "seat/trials": "7c19705617de9cb099aaea3bc2ad2e061ad539149e82469419305e0a56e099ea",
    "relative-plus/scores": "02be42561f64f3410fe1ce5cef7edf04ba635bbcace94e3c0f60cbbc29aaadd7",
    "relative-plus/fresh": "c8143d7a899ac37a6f1abc02f9722b99e2f03c4022defeba06d44be0452ddd4a",
    "relative/trials": "890b15e2faca174b24dfecc71978b0789f849a3a95821ff1dbccf7cd27b8b5ea",
}
ORACLES = {
    "position-plus": placement.oracle,
    "seat": machining.oracle,
    "relative-plus": relative.oracle,
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    data = {}
    for name, expected in FROZEN.items():
        path = ROOT / (name + ".jsonl")
        require(digest(path) == expected, "changed historical file " + name)
        data[name] = rows(path)
    trials = {
        "position-plus": data["position-plus/scores"],
        "seat": data["seat/trials"],
        "relative-plus": data["relative/trials"] + data["relative-plus/fresh"],
    }
    for family, items in trials.items():
        scores = data[family + "/scores"]
        saved = {r["id"]: r.get("new", r) for r in scores}
        require(len(saved) == len(scores) == len(items), "duplicate or missing trials")
        for r in items:
            previous = saved.pop(r["id"])
            require(previous["split"] == r["split"], "historical split mismatch")
            require(len(r["request"]["edits"]) == 1, "expected one historical edit")
            yield family, r, {k: previous[k] for k in ("nominal", "edited", "both")}


def transfer(row, pred):
    """Apply a change to the first defining mention, even when the model mislabels it."""
    bindings = pred["bindings"]
    require(len(bindings) == len(row["bindings"]), "mention count changed")
    edit = {}
    for name, value in row["request"]["edits"][0].items():
        i = row["bindings"].index(name)
        key = bindings[i]["parameter"]
        require(key not in edit, "distinct changes collapsed to one parameter")
        edit[key] = value
    return edit


def score(task):
    family, row, previous, pred, error = task
    result = dict(
        family=family,
        id=row["id"],
        split=row["split"],
        prompt=row["prompt"],
        specialist=previous,
        prediction=pred,
        error=error,
        nominal=False,
        edited=False,
        both=False,
    )
    if pred is None:
        return result
    target = row["request"]
    for state, reference_edit in [("nominal", {}), ("edited", target["edits"][0])]:
        # A broken reference must stop the benchmark, never count against the model.
        ref = ORACLES[family](target, reference_edit)
        try:
            patch = transfer(row, pred) if reference_edit else {}
            if patch:
                result["mapped_edit"] = patch
            graph = compile_graph(dict(pred["request"], edits=[patch] if patch else []))
            match = compare_shapes(ref, build(graph, patch or None)[0])
            result[state] = match["ok"]
            if not match["ok"]:
                result[state + "_error"] = match["error"] or match["status"]
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            result[state + "_error"] = str(exc)
    result["both"] = result["nominal"] and result["edited"]
    return result


def stats(group):
    return dict(
        total=len(group),
        accepted=sum(r["prediction"] is not None for r in group),
        nominal=sum(r["nominal"] for r in group),
        edited=sum(r["edited"] for r in group),
        both=sum(r["both"] for r in group),
        specialist_both=sum(r["specialist"]["both"] for r in group),
        gains=sum(r["both"] and not r["specialist"]["both"] for r in group),
        losses=sum(not r["both"] and r["specialist"]["both"] for r in group),
        rejections=dict(Counter(r["error"] for r in group if r["prediction"] is None)),
    )


def evaluate(out, jobs, parser_module=unified):
    import torch

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    scores = out / "transfer.jsonl"
    summary = out / "transfer.json"
    require(not scores.exists() and not summary.exists(), "choose a fresh output")
    weights = digest(parser_module.WEIGHTS)
    model = parser_module.load()
    tasks = []
    for family, row, previous in sources():
        try:
            pred, error = model.inspect(row["prompt"]), None
        except ValueError as exc:
            pred, error = None, str(exc)
        tasks.append((family, row, previous, pred, error))
    with ProcessPoolExecutor(jobs, initializer=worker, mp_context=get_context("spawn")) as pool:
        scored = list(pool.map(score, tasks))
    require(weights == digest(parser_module.WEIGHTS), "weights changed during benchmark")
    groups = {}
    for family in ORACLES:
        subset = [r for r in scored if r["family"] == family]
        groups[family] = dict(
            overall=stats(subset),
            splits={
                split: stats([r for r in subset if r["split"] == split])
                for split in sorted({r["split"] for r in subset})
            },
        )
    write_rows(scores, scored)
    write_json(
        summary,
        dict(
            inputs_sha256=FROZEN,
            weights_sha256=weights,
            scores_sha256=digest(scores),
            evaluator_sha256=digest(Path(__file__)),
            parser_sha256=digest(Path(parser_module.__file__)),
            groups=groups,
            overall=stats(scored),
        ),
    )
    print(stats(scored))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/unified-transfer"))
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    evaluate(args.output, args.jobs)
