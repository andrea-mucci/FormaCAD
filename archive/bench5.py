"""Replay matched CAD requests. Separate accepted designs, pending choices and silent errors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from pathlib import Path

import torch

from . import bench4 as old, bench4_fresh, bench4_fresh_cases, frame_eval
from .hybrid_native import require

b = old.b
BASE = b.ROOT / "results/gen4/scores.jsonl"
DIGEST = "d6684a24d10f4d44ba1a8853b84d6450e85ad1da83cba6add5d55a6ccf853297"


@cache
def model(version):
    from . import gen4, gen5

    torch.set_num_threads(1)
    return (gen5 if version == "gen5" else gen4).load()


def predict(version, prompt):
    try:
        return model(version).inspect(prompt)
    except ValueError as exc:
        return dict(error=str(exc))


def decision(a, ok):
    return dict(
        passed=bool(ok),
        returned="request" in a,
        asked=bool(a.get("clarification")),
        reminders=len(a.get("questions", [])) - int(bool(a.get("clarification"))),
    )


def task_kind(r):
    if r["group"] == "ask":
        return "ask"
    return "reject" if r["target"] is None else "design"


def stats(rows, version):
    pairs = [(r["task"], r[version]) for r in rows]
    designs = [a for kind, a in pairs if kind == "design"]
    return dict(
        passed=sum(a["passed"] for _, a in pairs),
        asked=sum(a["asked"] for _, a in pairs),
        direct=sum(a["passed"] and a["returned"] and not a["asked"] for a in designs),
        silent_wrong=sum(not a["passed"] and a["returned"] and not a["asked"] for _, a in pairs),
        rejected=sum(not a["returned"] for a in designs),
        reminders=sum(a["reminders"] for _, a in pairs),
    )


def totals(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["suite"] + "/" + r["task"], []).append(r)
    return {
        k: dict(n=len(group), **{m: stats(group, m) for m in ("gen4", "gen5")})
        for k, group in sorted(groups.items())
    }


def run_one(task):
    r, prior, sources = task
    # No targets, IDs or baseline decisions are passed into the parser.
    a = predict("gen5", r["prompt"])
    fresh = prior is None
    before = predict("gen4", r["prompt"]) if fresh else prior["predictions"]["gen4"]
    case = r | dict(suite="probes") if fresh else r
    refs = old.reference(case, sources)
    previous = old.measure(case, before, refs) if fresh else prior["scores"]["gen4"]
    reuse = (
        not fresh
        and r["suite"] not in ("transfer", "probes")
        and task_kind(r) == "design"
        and "request" in a
        and frame_eval.signature(a) == frame_eval.signature(before)
    )
    score = previous if reuse else old.measure(case, a, refs)
    compact = old.compact(a) | {k: a[k] for k in ("policy", "neural_operations") if k in a}
    return dict(
        suite=r["suite"],
        group=r["group"],
        id=r["id"],
        prompt=r["prompt"],
        task=task_kind(r),
        gen4=decision(before, previous["all_states"]),
        gen5=decision(a, score["all_states"]),
        reused=reuse,
        score=score,
        policy=a.get("policy"),
        error=a.get("error"),
        question=a.get("clarification"),
        prediction_sha256=b.fingerprint(compact),
        changed=frame_eval.signature(a) != frame_eval.signature(before),
        **(
            {"prediction": compact}
            if fresh or frame_eval.signature(a) != frame_eval.signature(before)
            else {}
        ),
    )


def tasks(sources):
    require(b.digest(BASE) == DIGEST, "Changed Gen-4 baseline")
    for r, prior in zip(old.cases(), b.read(BASE), strict=True):
        require(
            all(prior[k] == v for k, v in old.metadata(r).items()),
            "Different baseline prompt or reference",
        )
        yield r, prior, sources
    extra = list(bench4_fresh_cases.cases())
    require(b.fingerprint(extra) == bench4_fresh.FROZEN, "Changed follow-up")
    for r in extra:
        yield r | dict(suite="followup"), None, sources


def manifest():
    weights = old.bench3.weights()
    for name in ("human5.pt", "ops5.pt"):
        weights[name] = b.digest(b.ROOT / "weights" / name)
    return dict(weights=weights, gen4_sha256=DIGEST, followup_sha256=bench4_fresh.FROZEN)


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    scores = root / "scores.jsonl"
    report = root / "summary.json"
    if not args.verify:
        require(not scores.exists() and not report.exists(), "Choose a fresh output directory")
    info = manifest()
    inputs = list(tasks(args.sources))
    # Start expensive upstream reimports first, restore canonical order before writing.
    order = sorted(range(len(inputs)), key=lambda i: inputs[i][0]["suite"] != "transfer")
    results = {}
    with ProcessPoolExecutor(args.jobs, initializer=b.worker) as pool:
        for i, result in zip(order, pool.map(run_one, (inputs[j] for j in order)), strict=True):
            results[i] = result
            if len(results) % 100 == 0:
                print(len(results), flush=True)
    rows = [results[i] for i in range(len(inputs))]
    require(info == manifest(), "Weights changed during evaluation")
    data = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    info.update(n=len(rows), reused=sum(r["reused"] for r in rows), suites=totals(rows))
    if args.verify:
        require(scores.read_text() == data, "Different predictions or scores")
        require(
            old.read(report) == info | dict(scores_sha256=b.digest(scores)), "Different summary"
        )
    else:
        scores.write_text(data)
        old.bench3.dump(report, info | dict(scores_sha256=b.digest(scores)))
    print(json.dumps(info["suites"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
