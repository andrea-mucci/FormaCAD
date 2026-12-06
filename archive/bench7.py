"""Run Gen-7 on pinned historical, advanced and wording cases, including transfer reimports."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import hashlib
import json
from pathlib import Path

from . import bench6 as base, blind5, blind6, compose5, gen7, whole7
from .hybrid_native import require

ROOT = base.b.ROOT / "results/gen6"
PIN = {
    "scores.jsonl": "ff2b2d91c01683e1a3d4a6de0932b15a6c2170140692ed6cb111dbc6f7f8fc3e",
    "advanced.jsonl": "43a9f7961ec7a4a6c460695a80f8765cef4d25a3cb02e2df425df4379919168e",
    "blind6.json": "468b328e181951b15f81101b5c48d4926e45d200ca03b4f395814972646b0e73",
}


@cache
def model():
    return gen7.load()


def tasks(sources):
    for name, digest in PIN.items():
        require(base.b.digest(ROOT / name) == digest, "Changed baseline " + name)
    for (case, earlier, _, _), row in zip(
        base.tasks(sources), base.b.read(ROOT / "scores.jsonl"), strict=True
    ):
        require(
            all(case[k] == row[k] for k in ("suite", "group", "id", "prompt")),
            "Different main input",
        )
        require("prediction" in row or not row["changed"], "Missing Gen-6 graph")
        yield "main", case, row, row.get("prediction", earlier), sources
    for case, row in zip(base.advanced_cases(), base.b.read(ROOT / "advanced.jsonl"), strict=True):
        require(case["prompt"] == row["prompt"], "Different advanced input")
        yield "advanced", case, row, row["gen6"]["prediction"], None
    for case, row in zip(
        blind6.inputs(), base.old.read(ROOT / "blind6.json")["cases"], strict=True
    ):
        require(all(row[k] == v for k, v in case.items()), "Different wording input")
        yield "wording6", case, row, None, None


def evaluate(task):
    return score_task(task, model(), "gen7", gen7.ROUTES)


def score_task(task, parser, version, routes, *, reuse_scores=True):
    group, r, prior, before, sources = task
    prompt = r["prompt"]
    if group == "wording6":
        result = blind6.evaluate(parser, r, prior["references"])

        def decision(v):
            return dict(
                passed=v["ok"], returned="selected" in v, asked=bool(v.get("question")), reminders=0
            )

        return dict(
            suite=group,
            id=r["id"],
            prompt=prompt,
            task="design" if r["task"] == "explicit" else r["task"],
            gen6=decision(prior["gen6"]),
            **{version: decision(result)},
            prediction=result,
            route=result.get("route"),
        )
    try:
        a = parser.inspect(prompt)
    except ValueError as exc:
        a = dict(error=str(exc))
    changed = base.prev.frame_eval.signature(a) != base.prev.frame_eval.signature(before)
    reuse = False
    if group == "main":
        case = r | dict(suite="probes") if r["suite"] == "followup" else r
        reuse = (
            reuse_scores
            and not changed
            and "request" in a
            and prior["task"] == "design"
            and case["suite"] not in ("transfer", "probes")
        )
        score = (
            prior["score"]
            if reuse
            else base.old.measure(case, a, base.old.reference(case, sources))
        )
        ok = score["all_states"]
    else:
        refs = prior["targets"]
        ok = (
            blind5.score(r["group"], refs, a)["ok"]
            if r["suite"] == "wording"
            else compose5.score(r, a, refs)
        )
        score = dict(all_states=ok)
    keys = ("passed", "returned", "asked", "reminders")
    pred = base.compact(a)
    return dict(
        suite=r["suite"] if group == "main" else "advanced-" + r["suite"],
        id=r["id"],
        prompt=prompt,
        task=prior["task"],
        gen6={k: prior["gen6"][k] for k in keys},
        **{version: base.prev.decision(a, ok)},
        changed=changed,
        reused=reuse,
        score=score,
        route=a.get("route"),
        prediction_sha256=base.b.fingerprint(pred),
        **({"prediction": pred} if changed or a.get("route") in routes else {}),
    )


def summary(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["suite"] + "/" + row["task"], []).append(row)
    return {
        k: dict(
            n=len(g),
            whole7=sum(r["route"] == "whole7" for r in g),
            explicit7=sum(r["route"] == "explicit7" for r in g),
            **{v: base.prev.stats(g, v) for v in ("gen6", "gen7")},
        )
        for k, g in sorted(groups.items())
    }


def weights():
    return base.manifest()["weights"] | {whole7.WEIGHTS.name: base.b.digest(whole7.WEIGHTS)}


def run(args):
    inputs = list(tasks(args.sources))
    initial = weights()
    rows = [None] * len(inputs)
    with ProcessPoolExecutor(args.jobs, initializer=base.b.worker) as pool:
        order = sorted(range(len(inputs)), key=lambda i: inputs[i][1].get("suite") != "transfer")
        for n, (i, row) in enumerate(
            zip(order, pool.map(evaluate, [inputs[i] for i in order]), strict=True), 1
        ):
            rows[i] = row
            if n % 100 == 0:
                print(n, flush=True)
    require(initial == weights(), "Weights changed during evaluation")
    data = "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in rows)

    report = dict(
        n=len(rows),
        suites=summary(rows),
        weights=initial,
        baseline=PIN,
        reused=sum(r.get("reused", False) for r in rows),
        gains=sum(r["gen7"]["passed"] and not r["gen6"]["passed"] for r in rows),
        losses=sum(r["gen6"]["passed"] and not r["gen7"]["passed"] for r in rows),
        scores_sha256=hashlib.sha256(data.encode()).hexdigest(),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in [
        ("scores.jsonl", data),
        ("summary.json", json.dumps(report, indent=2, sort_keys=True) + "\n"),
    ]:
        path = args.output / name
        if args.verify:
            require(path.read_text() == content, "Different " + name)
        else:
            with path.open("x") as f:
                f.write(content)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
