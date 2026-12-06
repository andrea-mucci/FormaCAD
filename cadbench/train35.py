"""Train the small action ranker and exact-copy pointer from scratch on CPU."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from . import planner35 as p, corpus35, benchmark34, decisions34, tools34 as t

NEEDS = [
    ["stl"],
    ["step"],
    ["fcstd"],
    ["cq"],
    ["scad"],
    ["blend"],
    ["ocp"],
    ["step", "blend"],
    ["scad", "fcstd"],
    ["cq", "ocp"],
    ["stl", "step"],
    ["cq", "blend", "scad"],
]


def jobs(split, n):
    if split not in ("train", "test"):
        raise ValueError("unknown split")
    test = split == "test"
    r = random.Random(735 if test else 435)
    for i in range(n):
        # Held-out thin, close-clearance plates and fractional dimensions.
        vals = [
            r.uniform(80, 190),
            r.uniform(36, 65),
            r.uniform(3, 17),
            r.uniform(4, 23) if i % 5 else 0,
        ]
        if test:
            vals[2] = r.uniform(0.6, 1.9)
            vals[3] = vals[1] - r.uniform(1, 4)
        pairs = [(r.choice(keys), round(v, 3)) for keys, v in zip(p.ALIASES, vals, strict=True)]
        r.shuffle(pairs)
        if i % 11 == 0:
            pairs.pop()
        active = [k for k in p.TOOLS if r.random() < (0.67 if test else 0.85)]
        yield dict(
            plate=dict(pairs),
            available=active,
            need=r.choice(NEEDS),
            seconds={k: round(r.uniform(0.2, 12), 3) for k in p.TOOLS},
        )


def record(s, h, source, label=None):
    # Keep group identities in a separate audit view, never in the network input.
    return dict(
        x=p.features(s, h),
        label=label or p.fixed(s, h),
        source=source,
        provenance=dict(split="train", step=len(h), **s["group"]),
    )


def fingerprint(value):
    return hashlib.sha256(t.encode(value).encode()).hexdigest()


def write_tables(root, rows):
    data = root / "train.jsonl"
    with data.open("x") as f, (root / "groups.jsonl").open("x") as groups:
        for i, row in enumerate(rows):
            example = {k: row[k] for k in ("x", "label", "source")}
            print(t.encode(example), file=f)
            print(
                t.encode(dict(row=i, sha256=fingerprint(example), **row["provenance"])), file=groups
            )
    return data


def simulated(n):
    rng = random.Random(35)
    for job in jobs("train", n):
        s = p.prepare(job)
        s["group"] = dict(
            family="simulated_plate", design=fingerprint(job["plate"]), trajectory=fingerprint(job)
        )
        h = []
        while True:
            a = p.fixed(s, h)
            yield record(s, h, "simulated")
            if a not in p.TOOLS:
                break
            status = rng.choices(
                ["passed", "execution_error", "rejected", "invalid"], [6, 2, 2, 1]
            )[0]
            h.append(status)
            if status == "passed":
                s["need"] -= p.CAP[a]
            elif status == "execution_error":
                s["active"].discard(a)


def observed(plates, native):
    # Restrict reads to regenerated training cases. Recheck artifact hashes.
    summary = json.loads((plates / "summary.json").read_text())
    count = summary["requested_training_per_tool"]
    if (
        summary["schema"] != "formacad.benchmark34.v1"
        or not summary["tools"]
        or not set(summary["tools"]) <= t.FILES.keys()
        or type(count) is not int
        or not 1 <= count <= 10000
    ):
        raise ValueError("invalid training benchmark")
    for tool in summary["tools"]:
        for name, goal, draft in benchmark34.train_cases(
            summary["requested_training_per_tool"], summary["seed"]
        ):
            trace = decisions34.verified(plates / tool / name, tool, goal, draft)
            s = p.prepare(dict(plate=goal, available=[tool], need=["stl"]))
            s["group"] = dict(
                family="verified_plate",
                design=fingerprint(goal),
                trajectory=fingerprint([tool, goal, draft]),
            )
            yield record(s, [], "observed_plate_start", tool)
            h = []
            for event in trace["attempts"]:
                h.append(event["status"])
                if h[-1] == "passed":
                    s["need"].clear()
                yield record(s, h, "observed_plate", "accept" if h[-1] == "passed" else tool)
    for row, trace in corpus35.verified(native, "train"):
        s = p.prepare(dict(native=row["request"]))
        s["group"] = dict(
            family=row["family"], design=row["request_sha256"], trajectory=row["trace_sha256"]
        )
        yield record(s, [], "observed_native_start", "native")
        event = trace["attempts"][0]
        if row["valid"]:
            s["need"].clear()
        else:
            s["active"].discard("native")
        yield record(s, [event["status"]], "observed_native", "accept" if row["valid"] else "stop")


def train(rows, seed, epochs=45):
    torch.manual_seed(seed)
    model = p.Policy()
    opt = torch.optim.AdamW(model.parameters(), lr=0.009, weight_decay=0.0001)
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    y = torch.tensor([p.ACTIONS.index(r["label"]) for r in rows])
    # Supervise the source position for each output field on shuffled alias sets.
    rng = random.Random(seed)
    keys = [rng.sample([2 * j + rng.randrange(2) for j in range(4)], 4) for _ in range(256)]
    ids = torch.tensor(keys)
    positions = (ids // 2).argsort(1)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(256):
            loss = F.cross_entropy(model(x[batch]), y[batch]) + F.cross_entropy(
                model.pointer(ids), positions
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--plates", type=Path, required=True)
    a.add_argument("--native", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--seeds", type=int, nargs="+", default=[35, 36, 37])
    args = a.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    root = args.output
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = list(simulated(6000)) + list(observed(args.plates, args.native))
    data = write_tables(root, rows)
    summary = dict(
        rows=Counter(r["source"] for r in rows),
        labels=Counter(r["label"] for r in rows),
        sha256=t.digest(data),
        groups_sha256=t.digest(root / "groups.jsonl"),
        torch=str(torch.__version__),
        models={},
    )
    for seed in args.seeds:
        start = time.monotonic()
        model = train(rows, seed)
        path = root / f"{seed}.pt"
        torch.save(
            dict(schema=p.VERSION, state=model.state_dict(), seed=seed, training=summary["sha256"]),
            path,
        )
        summary["models"][seed] = dict(
            parameters=sum(v.numel() for v in model.parameters()),
            seconds=time.monotonic() - start,
            sha256=t.digest(path),
        )
    t.save(root / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
