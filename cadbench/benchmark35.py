"""Compare a fixed capability planner and learned policy under the same two-call cap."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from statistics import median

import torch

from . import corpus35, planner35 as p, train35, tools34 as t


def offline(model):
    counts = Counter()
    for job in train35.jobs("test", 1200):
        s = p.prepare(job)
        h = []
        counts["jobs"] += 1
        if not s["issue"]:
            counts["copy_tasks"] += 1
            counts["exact_copy"] += int(model is None or model.copy(job["plate"]) == s["target"])
        while True:
            decision = p.choose(model, s, h)
            a = decision["action"]
            if a in p.TOOLS and model is not None and model.copy(job["plate"]) != s["target"]:
                a = "stop"
            expected = p.fixed(s, h)
            valid = p.options(s, h)
            if not h:
                counts["raw_first_agree"] += int(decision["raw"] == expected)
                counts["first_agree"] += int(a == expected)
                if expected in p.TOOLS:
                    counts["feasible"] += 1
                    counts["raw_first_feasible"] += int(decision["raw"] in valid[:-1])
                    counts["first_feasible"] += int(a in valid[:-1])
                counts["raw_unnecessary_ask"] += int(decision["raw"] == "ask" and not s["issue"])
                counts["unnecessary_ask"] += int(a == "ask" and not s["issue"])
                counts["requires_question"] += int(expected == "ask")
                counts["impossible"] += int(expected == "stop")
                goal = "accept" if expected in p.TOOLS else expected
            counts["mask_changes"] += int(decision["raw"] != a)
            counts["decisions"] += 1
            if a not in p.TOOLS:
                counts["correct_terminal"] += int(a == goal)
                if goal == "accept":
                    counts["covered"] += int(a == "accept")
                break
            # Capability simulation only. No geometry success is inferred here.
            s["need"] -= p.CAP[a]
            h.append("passed")
    return dict(counts)


def live_cases():
    plate = dict(bore_diameter=16.5, y_span=43.25, width=81.75, z_span=3.5)
    for name, need in [
        ("step", ["step"]),
        ("cq", ["cq"]),
        ("ocp", ["ocp"]),
        ("scad", ["scad"]),
        ("blend", ["blend"]),
        ("dual", ["blend", "fcstd"]),
        ("scripts", ["cq", "scad"]),
    ]:
        yield name, dict(plate=plate, need=need), None, "accept", None
    yield "missing", dict(plate=dict(plate, width=None)), None, "ask", None
    yield "conflict", dict(plate=dict(plate, x_span=55)), None, "ask", None
    yield "disabled", dict(plate=plate, available=["openscad"]), None, "stop", None
    yield "budget", dict(plate=plate, need=["blend", "scad", "fcstd"]), None, "stop", None
    yield "alternate", dict(plate=plate, available=["cadquery", "blender"]), None, "accept", None
    yield "outage", dict(plate=plate), "outage", "accept", None
    yield "no_fallback", dict(plate=plate, available=["occt"]), "outage", "stop", None
    yield (
        "repair",
        dict(
            plate=plate,
            need=["scad"],
            draft=dict(width=81.75, length=43.25, thickness=3.5, diameter=0),
        ),
        None,
        "accept",
        None,
    )
    for i, row in enumerate(corpus35.examples()):
        if row["split"] == "test":
            yield (
                f"native-{i}",
                dict(native=row["request"], need=["step", "fcstd", "cq"]),
                None,
                ("accept" if row["valid"] else "stop"),
                row,
            )


def run(item):
    model, root, (name, job, fault, goal, row) = item
    out = root / name
    plan = p.execute(model, job, out, fault=fault)
    steps = plan["steps"]
    final = steps[-1]["action"]
    first = steps[0]
    s = p.prepare(job)
    s["active"] &= set(plan["available"])
    choices = p.options(s, [])
    valid = choices[:-1] or choices
    ok = final == goal and bool(plan["accepted"]) == (goal == "accept")
    states = 0
    if row:
        if row["valid"]:
            states = len(first.get("event", {}).get("inspection", {}).get("checks", []))
            ok = ok and states == 1 + len(row["request"]["edits"])
        else:
            log = out / "native/build-1.log"
            ok = (
                ok
                and log.is_file()
                and corpus35._expected_error(row["request"])
                in log.read_text(errors="replace").splitlines()
            )
    for step in steps:
        event = step.get("event", {})
        base = out / "native" if step["action"] == "native" else out
        for f, digest in event.get("artifacts", {}).items():
            if t.digest(base / event["directory"] / f) != digest:
                raise ValueError("artifact mismatch")
    return dict(
        name=name,
        correct=ok,
        goal=goal,
        final=final,
        states=states,
        accepted=bool(plan["accepted"]),
        first_valid=first["action"] in valid,
        raw_first_valid=first["raw"] in valid,
        unnecessary_ask=final == "ask" and goal != "ask",
        simulated_outages=int(fault == "outage" and "event" in first),
        attempts=sum("event" in step for step in steps),
        seconds=plan["seconds"],
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--models", type=Path, nargs="+", required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = a.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    root = args.output
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    models = [None, *map(p.load, args.models)]
    simulation = [offline(m) for m in models]
    t.save(
        root / "offline.json",
        dict(models=["fixed", *[t.digest(f) for f in args.models]], scores=simulation),
    )
    print(simulation, flush=True)
    # Prespecified first seed. Interleave policies, alternating order across cases.
    tasks = [
        (models[j], root / ("fixed", "learned")[j], case)
        for i, case in enumerate(live_cases())
        for j in (i % 2, 1 - i % 2)
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, tasks))
    summary = {}
    for key in ("fixed", "learned"):
        rows = [r for task, r in zip(tasks, results, strict=True) if task[1].name == key]
        totals = {
            k: sum(r[k] for r in rows)
            for k in (
                "correct",
                "states",
                "accepted",
                "first_valid",
                "raw_first_valid",
                "unnecessary_ask",
                "simulated_outages",
                "attempts",
                "seconds",
            )
        }
        summary[key] = dict(
            **totals,
            tasks=len(rows),
            expected_artifacts=sum(r["goal"] == "accept" for r in rows),
            median_seconds=median(r["seconds"] for r in rows),
        )
        t.save(root / key / "scores.json", rows)
    t.save(root / "summary.json", summary)
    print(summary)
    return int(any(v["correct"] != v["tasks"] for v in summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())
