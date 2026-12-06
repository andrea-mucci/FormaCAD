"""Matched Gen-5 regression and full-prompt advanced comparisons with standalone decoding."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
import json
from pathlib import Path

import torch

from . import bench5 as prev, blind5, blind5_cases, compose5, compose5_cases, gen6, ops5_eval
from .hybrid_native import require

old = prev.old
b = prev.b
ROOT = b.ROOT / "results/gen5"
BASE = "b6f46f6e8908f5a5fbd9458470ff67aa54e8d5c74d054cbb0784d25bdb8ed83b"


@cache
def model(version):
    torch.set_num_threads(1)
    if version == "gen5":
        return prev.model(version)
    return gen6.load(strict=version == "whole")


def predict(version, prompt):
    try:
        return model(version).inspect(prompt)
    except ValueError as exc:
        return dict(error=str(exc))


def compact(a):
    keys = ("trace", "feedback", "policy", "normalization", "neural_operations", "corroborated_by")
    return old.compact(a) | {k: a[k] for k in keys if k in a}


def regression(task):
    r, before, prior, sources = task
    a = predict("gen6", r["prompt"])
    followup = r["suite"] == "followup"
    case = r | dict(suite="probes") if followup else r
    refs = old.reference(case, sources)
    changed = prev.frame_eval.signature(a) != prev.frame_eval.signature(before)
    reuse = (
        not changed
        and not followup
        and r["suite"] not in ("transfer", "probes")
        and "request" in a
        and prior["task"] == "design"
    )
    score = prior["score"] if reuse else old.measure(case, a, refs)
    prediction = compact(a)
    return {k: prior[k] for k in ("suite", "group", "id", "prompt", "task", "gen5")} | dict(
        gen6=prev.decision(a, score["all_states"]),
        route=a.get("route"),
        changed=changed,
        reused=reuse,
        score=score,
        policy=a.get("policy"),
        normalization=a.get("normalization"),
        error=a.get("error"),
        question=a.get("clarification"),
        prediction_sha256=b.fingerprint(prediction),
        **({"prediction": prediction} if changed or a.get("trace") or a.get("feedback") else {}),
    )


def tasks(sources):
    path = ROOT / "scores.jsonl"
    require(b.digest(path) == BASE, "Changed Gen-5 baseline")
    for (r, earlier, _), prior in zip(prev.tasks(sources), b.read(path), strict=True):
        require(
            all(r[k] == prior[k] for k in ("suite", "group", "id", "prompt")),
            "Different benchmark input",
        )
        # Gen-5 stores changed designs in full and references matching Gen-4 graphs.
        before = prior.get("prediction")
        if before is None:
            require(not prior["changed"] and earlier is not None, "Missing previous graph")
            before = earlier["predictions"]["gen4"]
        yield r, before, prior, sources


def advanced_cases():
    for r in compose5_cases.cases():
        yield r | dict(suite="composition")
    for r in blind5_cases.cases():
        yield dict(
            suite="wording",
            id=r["id"],
            group=r["task"],
            prompt=r["prompt"],
            canonical=r["canonical"],
        )
    for i, r in enumerate(old.read(ROOT / "ops5.json")["rows"]):
        spec = {o["kind"]: o["expected"] for o in r["operations"]}
        request = ops5_eval.request(spec)
        p = request["parameters"]
        edit = dict(f1_length=19, finish_size=2.25)
        edit.update({k: 0.95 * v for k, v in p.items() if k.startswith("pitch_")})
        yield dict(
            suite="frames",
            id=str(i + 1),
            group="explicit",
            prompt=r["prompt"],
            target=request,
            edit=edit,
        )


@cache
def reference(text):
    return prev.model("gen4").inspect(text)["request"]


def advanced(r):
    task = r["group"] if r["group"] in ("ask", "reject") else "design"
    row = {k: r[k] for k in ("suite", "group", "id", "prompt")} | dict(task=task)
    predictions = {m: predict(m, r["prompt"]) for m in ("gen5", "whole", "gen6")}
    refs = (
        [r["target"]]
        if "target" in r
        else [
            reference(t)
            for t in r.get(
                "canonical", r.get("answers", [r["reference"]] if "reference" in r else [])
            )
        ]
    )
    row.update(targets=refs, edit=r.get("edit"))
    for version, a in predictions.items():
        if r["suite"] == "wording":
            ok = blind5.score(r["group"], refs, a)["ok"]
        else:
            ok = compose5.score(r, a, refs)
        row[version] = prev.decision(a, ok) | dict(route=a.get("route"), prediction=compact(a))
    return row


def totals(rows, versions):
    groups = {}
    for r in rows:
        groups.setdefault(r["suite"] + "/" + r["task"], []).append(r)
    return {
        k: dict(
            n=len(g),
            **{m: prev.stats(g, m) for m in versions},
            whole_selected=sum((r.get("route") or r["gen6"].get("route")) == "whole6" for r in g),
            normalized=sum(
                bool(r.get("normalization") or r["gen6"].get("prediction", {}).get("normalization"))
                for r in g
            ),
        )
        for k, g in sorted(groups.items())
    }


def manifest():
    weights = prev.manifest()["weights"]
    for name in ("whole6.pt", "ask6.pt", "feedback6.pt"):
        weights[name] = b.digest(b.ROOT / "weights" / name)
    return dict(weights=weights, gen5_sha256=BASE)


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    extended = args.advanced
    path = root / ("advanced.jsonl" if extended else "scores.jsonl")
    report = root / ("advanced.json" if extended else "summary.json")
    if not args.verify:
        require(not path.exists() and not report.exists(), "Choose a fresh output directory")
    info = manifest()
    if extended:
        inputs = list(advanced_cases())
        info["inputs_sha256"] = b.fingerprint(inputs)
    else:
        require(args.sources is not None, "Supply pinned upstream files with --sources")
        inputs = list(tasks(args.sources))
    results = {}
    with ProcessPoolExecutor(args.jobs, initializer=b.worker) as pool:
        pending = {
            pool.submit(advanced if extended else regression, t): i for i, t in enumerate(inputs)
        }
        for n, f in enumerate(as_completed(pending), 1):
            results[pending[f]] = f.result()
            if n % (10 if extended else 100) == 0:
                print(n, flush=True)
    rows = [results[i] for i in range(len(inputs))]
    require(info["weights"] == manifest()["weights"], "Weights changed during evaluation")
    data = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    versions = ("gen5", "whole", "gen6") if extended else ("gen5", "gen6")
    info.update(
        n=len(rows), reused=sum(r.get("reused", False) for r in rows), suites=totals(rows, versions)
    )
    if args.verify:
        require(path.read_text() == data, "Different predictions or scores")
        require(old.read(report) == info | dict(scores_sha256=b.digest(path)), "Different summary")
    else:
        path.write_text(data)
        old.bench3.dump(report, info | dict(scores_sha256=b.digest(path)))
    print(json.dumps(info["suites"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sources", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--advanced", action="store_true")
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
