"""Controlled backend parity and injected-error tests, with private training traces."""

import argparse
import os
from pathlib import Path
import random
from statistics import median

from . import tools34 as t


def cases():
    for name, w, length, h, d, wrong in (
        ("solid", 48, 29, 5, 0, None),
        ("bored", 48, 29, 5, 12, None),
        ("thin", 54.5, 33.25, 1.5, 30, None),
        ("missing", 48, 29, 5, 12, 0),
        ("wrong_size", 54.5, 33.25, 1.5, 30, 12),
        ("extra", 48, 29, 5, 0, 12),
    ):
        goal = dict(width=w, length=length, thickness=h, diameter=d)
        yield name, goal, None if wrong is None else dict(goal, diameter=wrong)


def examples(trace):
    # Post-action measurements are labels for the current call and history for the next.
    history = []
    for event in trace["attempts"]:
        call = dict(tool=event["tool"], proposal=event["proposal"])
        observation = dict(status=event["status"], inspection=event.get("inspection"))
        yield dict(
            schema="formacad.execution34.v1",
            input=dict(target=trace["target"], history=list(history), call=call),
            label=dict(observation=observation, action=event["action"]),
        )
        history.append(dict(call=call, observation=observation))


def train_cases(count, seed):
    rng = random.Random(seed)
    for i in range(count):
        w, length = rng.randint(60, 160), rng.randint(35, 59)
        goal = dict(
            width=w,
            length=length,
            thickness=rng.randint(2, 18),
            diameter=rng.randint(5, length - 4),
        )
        if i % 4 == 3:
            goal["diameter"] = 0
        proposal = dict(goal)
        if i % 4 == 1:
            proposal["diameter"] = 0
        elif i % 4 == 2:
            proposal["thickness"] += 2
        elif i % 4 == 3:
            proposal["diameter"] = 8
        yield f"train-{i:04}", goal, proposal


def benchmark(root, tools, train=0, seed=34):
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    summary = {}
    with (root / "train.jsonl").open("x") as stream:
        for tool in tools:
            clean = detected = repaired = trained = rows = 0
            times = []
            for name, goal, proposal in cases():
                trace = t.run(tool, goal, root / tool / name, proposal=proposal)
                events = trace["attempts"]
                if proposal is None:
                    clean += int(bool(trace["accepted"]))
                    times.append(events[0]["seconds"])
                else:
                    rejected = events[0]["status"] == "rejected"
                    detected += int(rejected)
                    repaired += int(rejected and len(events) == 2 and bool(trace["accepted"]))
            for name, goal, proposal in train_cases(train, seed):
                trace = t.run(tool, goal, root / tool / name, proposal=proposal)
                if not trace["accepted"]:
                    continue
                trained += 1
                for example in examples(trace):
                    stream.write(t.encode(example) + "\n")
                    rows += 1
            summary[tool] = dict(
                clean=clean,
                detected=detected,
                repaired=repaired,
                median_clean_seconds=median(times),
                training_runs=trained,
                rows=rows,
            )
            print(tool, summary[tool], flush=True)
    t.save(
        root / "summary.json",
        dict(
            schema="formacad.benchmark34.v1",
            seed=seed,
            requested_training_per_tool=train,
            tools=summary,
        ),
    )
    return all(
        r["clean"] == r["detected"] == r["repaired"] == 3 and r["training_runs"] == train
        for r in summary.values()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tools", nargs="+", choices=t.FILES, default=list(t.FILES))
    p.add_argument(
        "--train", type=int, default=0, help="additional synthetic training tasks per tool"
    )
    p.add_argument("--seed", type=int, default=34)
    a = p.parse_args()
    if not 0 <= a.train <= 10000 or len(set(a.tools)) != len(a.tools):
        p.error("expected distinct tools and 0 to 10000 training tasks per tool")
    os.umask(0o077)
    return 0 if benchmark(a.output, a.tools, a.train, a.seed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
