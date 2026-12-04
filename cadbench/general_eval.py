"""Compare the shared placement checkpoint with the previous release on fixed prompts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import torch
from . import (
    general as g,
    general_data,
    unified,
    unified_data,
    unified_eval as ev,
    unified_transfer as transfer,
)
from .hybrid_data import worker
from .hybrid_native import require

OLD = g.ROOT / "results/unified"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def trials():
    return (
        [r for r in unified_data.data() if r["split"] in ("test", "wording")]
        + read(OLD / "challenge.jsonl")
        + [r for r in general_data.data() if r["split"] == "advanced"]
        + read(g.OUT / "fresh.jsonl")
        + read(g.OUT / "blind.jsonl")
    )


def predict(model, prompt, **kwargs):
    try:
        return model.inspect(prompt, **kwargs)
    except ValueError as exc:
        return dict(error=str(exc))


def paired(task):
    row, current, old, prior, plain = task
    result = ev.assess((row, current))
    if prior is not None:
        # A stored score can be reused only for an identical graph and identical edit mapping.
        for key in ("request", "bindings"):
            require(
                old.get(key) == prior["proposal"].get(key),
                "Previous prediction changed " + row["id"],
            )
        previous = prior["final"]["all_states"]
    else:
        previous = ev.assess((row, old))["final"]["all_states"] if "request" in old else False
    same = all(current.get(k) == plain.get(k) for k in ("request", "bindings"))
    control = result["final"] if same else ev.assess((row, plain))["final"]
    return dict(
        **result,
        previous=previous,
        previous_error=old.get("error"),
        prompt=row["prompt"],
        without_normalization=control,
        control_proposal=None if same else plain,
    )


def metrics(rows):
    counts = Counter()
    for r in rows:
        ok = r["final"]["all_states"]
        counts["without_normalization"] += r["without_normalization"]["all_states"]
        counts["previous"] += r["previous"]
        counts["gained"] += ok and not r["previous"]
        counts["lost"] += r["previous"] and not ok
        if "request" in r["proposal"]:
            group = "question" if r["proposal"].get("questions") else "no_question"
            counts[group] += 1
            counts[group + "_correct"] += ok
    return ev.summarize(rows) | dict(counts)


def mixed(out, jobs):
    rows = trials()
    prior = {r["id"]: r for r in read(OLD / "scores.jsonl")}
    current, old = g.load(), unified.load()
    tasks = []
    for r in rows:
        g.labels(r)
        tasks.append(
            (
                r,
                predict(current, r["prompt"]),
                predict(old, r["prompt"]),
                prior.pop(r["id"], None),
                predict(current, r["prompt"], normalize=False),
            )
        )
    require(
        not prior and len(set(r["id"] for r in rows)) == len(rows),
        "Incomplete or duplicate evaluation cases",
    )
    print("Frozen predictions", len(tasks), flush=True)
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        results = list(pool.map(paired, tasks))
    blind = [r for r in results if r["split"] == "blind"]
    require(
        [r["id"] for r in blind] == [f"blind{i:04}" for i in range(20)], "Missing contrast pair"
    )
    pairs = [
        dict(
            ids=[a["id"], b["id"]],
            both=a["final"]["all_states"] and b["final"]["all_states"],
            exact=a["final"]["exact"] and b["final"]["exact"],
        )
        for a, b in zip(blind[::2], blind[1::2], strict=True)
    ]
    report = dict(
        contrast_pairs=pairs,
        blind_sha256=transfer.digest(g.OUT / "blind.jsonl"),
        weights_sha256=transfer.digest(g.WEIGHTS),
        previous_sha256=transfer.digest(unified.WEIGHTS),
        fresh_sha256=transfer.digest(g.OUT / "fresh.jsonl"),
        trials_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        splits={
            k: metrics([r for r in results if r["split"] == k])
            for k in dict.fromkeys(r["split"] for r in results)
        },
    )
    (out / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


def historical(out, jobs):
    transfer.evaluate(out, jobs, g)
    before = {(r["family"], r["id"]): r for r in read(OLD / "transfer.jsonl")}
    model = unified.load()
    groups = {}
    for r in read(out / "transfer.jsonl"):
        old = before.pop((r["family"], r["id"]))
        proposal = predict(model, r["prompt"])
        for key in ("request", "bindings"):
            require(
                proposal.get(key) == (old["prediction"] or {}).get(key),
                "Historical baseline changed",
            )
        c = groups.setdefault(r["family"], Counter())
        c["total"] += 1
        c["previous"] += old["both"]
        c["current"] += r["both"]
        c["gained"] += r["both"] and not old["both"]
        c["lost"] += old["both"] and not r["both"]
        if r["prediction"]:
            group = "question" if r["prediction"]["questions"] else "no_question"
            c[group] += 1
            c[group + "_correct"] += r["both"]
    require(not before, "Missing historical cases")
    (out / "paired.json").write_text(json.dumps(groups, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--suite", choices=["mixed", "historical", "both"], default="both")
    a = p.parse_args()
    torch.set_num_threads(1)
    a.output.mkdir(parents=True, exist_ok=True)
    if a.suite != "historical":
        mixed(a.output, a.jobs)
    if a.suite != "mixed":
        historical(a.output, a.jobs)


if __name__ == "__main__":
    main()
