"""Generate aligned feature tracks, train a repair ranker and test unseen edits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import random
from threading import Lock

import numpy as np
import torch

from . import corpus35, native34, recover36 as rec, tools34, unified_geometry as geo

# Disjoint feature combinations, including compound angles and edge references.
FAMILIES = {
    "train": [
        ("slot_x", "counterbore"),
        ("compound", "boss"),
        ("pocket", "slot_y"),
        ("bored_boss", "rectangle"),
        ("tilted_y", "square"),
        ("recessed_boss", "countersink"),
        ("counterbore", "slot_x"),
        ("rectangle", "bored_boss"),
    ],
    "test": [
        ("compound", "recessed_boss"),
        ("slot_y", "countersink"),
        ("counterbore", "rectangle"),
        ("tilted_y", "bored_boss"),
    ],
}


def example(split, index):
    pairs = FAMILIES[split]
    pair, center = pairs[index % len(pairs)]
    rng = random.Random(f"36-{split}-{index}")
    req = corpus35._request(pair, center, None, rng.randrange(4))
    p = req["parameters"]
    p.update(width=rng.randint(148, 198), depth=rng.randint(78, 100), margin=rng.randint(26, 32))
    req.pop("edits")
    links = req["relations"]
    links["pitch"] = dict(
        terms=[
            dict(source="margin", scale=1),
            dict(source="gauge", scale=rng.choice([0.25, 0.5, 0.75])),
        ],
        offset=1,
    )
    links["row"] = dict(source="depth", scale=0.375, offset=rng.randint(0, 5))
    req["features"][0].update(
        x_from=rng.choice(["left", "right"]), y_from=rng.choice(["top", "bottom"]), y="row"
    )
    if "lean" in p:
        del p["lean"]
        links["lean"] = dict(source="slope", scale=-0.5, offset=-2)
    geo.compile_graph(req)
    probes = [{}] + [
        {k: round(v + rng.uniform(-0.45, 0.45), 5) for k, v in sorted(p.items())} for _ in range(16)
    ]
    data = rec.observe(req, probes)
    faults = {}
    for key in sorted(data["states"][0]["fields"]):
        if rng.random() < 0.55:
            j = rng.randint(1, 16)
            data["states"][j]["fields"][key] += rng.choice([-1, 1]) * 10 ** rng.uniform(
                -2 if split == "train" else -3, 0
            )
            faults[key] = j
    return dict(
        split=split,
        index=index,
        family=[pair, center],
        target=req,
        observations=data,
        faults=faults,
    )


def train(rows, root, seed):
    xs, ys = [], []
    for row in rows:
        if row["split"] != "train" or tuple(row["family"]) not in FAMILIES["train"]:
            raise ValueError("non-training family")
        _, keys, *_, stats = rec.candidates(row["observations"], 1e-7)
        for k, s in zip(keys, stats, strict=True):
            if k in row["faults"]:
                xs.append(s)
                ys.append(row["faults"][k] - 1)
    x = torch.tensor(np.stack(xs), dtype=torch.float32)
    y = torch.tensor(ys)
    torch.manual_seed(seed)
    model = rec.ranker()
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    for _ in range(35):
        for idx in torch.randperm(len(x)).split(128):
            loss = torch.nn.functional.cross_entropy(model(x[idx]).squeeze(-1), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    path = root / f"{seed}.pt"
    torch.save(
        dict(
            state=model.state_dict(), seed=seed, train_sha256=tools34.digest(root / "train.jsonl")
        ),
        path,
    )
    return dict(
        seed=seed,
        tracks=len(y),
        parameters=sum(t.numel() for t in model.parameters()),
        sha256=tools34.digest(path),
    )


def changes(req):
    p = req["parameters"]
    return [
        dict(width=p["width"] + 12),
        dict(gauge=p["gauge"] + 0.5),
        dict(
            depth=p["depth"] + 6,
            margin=p["margin"] - 2,
            **({"slope": p["slope"] + 2} if "slope" in p else {}),
        ),
    ]


def matches(target, pred, edits):
    a, b = [rec.observe(r, edits)["states"] for r in (target, pred)]
    return all(
        abs(s["fields"][k] - v) < 1e-7
        for s, t in zip(a, b, strict=True)
        for k, v in t["fields"].items()
    )


def evaluate(rows, model):
    counts = dict(
        designs=len(rows),
        one_shot=0,
        guarded=0,
        corrected_fields=0,
        faults_localized=0,
        edits=0,
        indirect_locks_blocked=0,
        undo=0,
        insufficient_blocked=0,
        conflicts_blocked=0,
    )
    for row in rows:
        data = row["observations"]
        target = row["target"]
        probes = changes(target)
        try:
            pred, report = rec.recover(data, model)
        except rec.Review:
            continue
        counts["corrected_fields"] += report["fallback_fields"]
        counts["faults_localized"] += report["excluded_observations"] == row["faults"]
        good = matches(target, pred, [{}, *probes])
        counts["guarded"] += good
        counts["one_shot"] += good and not report["fallback_fields"]
        for change in probes:
            updated = rec.edit(pred, change, ["thickness"])
            counts["edits"] += matches(rec.edit(target, change), updated, [{}])
            restored = rec.edit(updated, {k: pred["parameters"][k] for k in change})
            counts["undo"] += restored == pred
        try:
            rec.edit(pred, probes[0], ["@f0_x"])
        except rec.Review:
            counts["indirect_locks_blocked"] += 1
        broken = deepcopy(data)
        for j in (1, 2):
            broken["states"][j]["fields"]["f0_x"] += 10 * j
        for bad, key in [
            (dict(data, states=data["states"][:2]), "insufficient_blocked"),
            (broken, "conflicts_blocked"),
        ]:
            try:
                rec.recover(bad, model)
            except rec.Review:
                counts[key] += 1
    return counts


# CadQuery resolves overloaded methods lazily in a process-wide dispatch cache.
# Keep independent sandbox workers parallel and serialize the in-process oracle.
_ORACLE_LOCK = Lock()


def live(row, model, root):
    # Start from the first edited snapshot so the reverse edit is an actual CAD rebuild.
    target = row["target"]
    pred, report = rec.recover(row["observations"], model)
    edits = changes(target)
    moved = rec.edit(pred, edits[0], ["thickness"])
    reverse = dict(width=pred["parameters"]["width"])
    moved["edits"] = [reverse, reverse | edits[1], reverse | edits[2]]
    folder = root / f"{row['split']}-{row['index']}"
    trace = native34.execute(moved, folder)
    record = dict(case=folder.name, repair=report, passed=False, states=0)
    if trace["accepted"]:
        checks = trace["attempts"][0]["inspection"]["checks"]
        errors = []
        for check, change in zip(checks, [edits[0], {}, *edits[1:]], strict=True):
            with _ORACLE_LOCK:
                solid = geo.read_shape(folder / trace["accepted"] / check["step"])
                match = geo.compare_shapes(geo.oracle(target, change), solid)
            if not match["ok"]:
                return record
            errors.append(match["relative_difference"])
        record.update(passed=True, states=len(errors), max_difference=max(errors))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--live", type=int, default=0, choices=range(97), help="native cases per split"
    )
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 5))
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    root = args.output
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = {}
    summary = {}
    for split, n in [("train", 512), ("test", 96)]:
        data[split] = [example(split, i) for i in range(n)]
        with (root / f"{split}.jsonl").open("x") as stream:
            for row in data[split]:
                stream.write(tools34.encode(row) + "\n")
        summary[split] = dict(designs=n, sha256=tools34.digest(root / f"{split}.jsonl"))
    tools34.save(root / "example.json", data["test"][0]["observations"])
    summary["fixed"] = evaluate(data["test"], None)
    for seed in (36, 37, 38):
        result = train(data["train"], root, seed)
        result.update(evaluate(data["test"], rec.load(root / f"{seed}.pt")))
        summary[str(seed)] = result
        tools34.save(root / f"metrics-{seed}.json", result)
    model = rec.load(root / "36.pt")
    with ThreadPoolExecutor(args.jobs) as pool:
        cases = [row for split in data for row in data[split][: args.live]]
        results = list(pool.map(lambda row: live(row, model, root), cases))
    tools34.save(root / "native.json", results)
    summary["native"] = dict(
        attempts=len(results),
        passed=sum(r["passed"] for r in results),
        states=sum(r["states"] for r in results),
    )
    tools34.save(root / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return int(any(not r["passed"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
