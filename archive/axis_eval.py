"""Score explicit axis checks separately from the frozen encoder comparison."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from . import frame_eval as e, frame as f, axis_check
from .hybrid_data import worker
from .hybrid_native import require


def assess(task):
    family, row, base = task
    predictions = dict(base["predictions"])
    changed = []
    for name in ("cnn", "transformer"):
        a = predictions[name]
        if "request" not in a:
            continue
        try:
            b = axis_check.check(a)
        except ValueError as exc:
            b = dict(error=str(exc))
        if e.signature(a) != e.signature(b):
            changed.append(name)
        predictions[name] = b
    result = e.evaluate((family, row, predictions)) if changed else base
    return dict(
        group=family,
        id=row["id"],
        before=base["scores"],
        after=result["scores"],
        changes={k: predictions[k] for k in changed},
        probe=base if family == "axis_probe" else None,
    )


def totals(rows):
    result = dict(n=len(rows))
    for k in e.MODELS:
        pairs = [(r["before"][k]["all_states"], r["after"][k]["all_states"]) for r in rows]
        result[k] = dict(
            before=sum(a for a, b in pairs),
            after=sum(b for a, b in pairs),
            gain=sum(b and not a for a, b in pairs),
            loss=sum(a and not b for a, b in pairs),
            changed=sum(k in r["changes"] for r in rows),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, default=f.OUT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(1)
    source = args.baseline / "scores.jsonl"
    report = json.loads((args.baseline / "summary.json").read_text())
    require(report["scores_sha256"] == e.legacy.digest(source), "Baseline changed")
    models = {
        k: module.load(path) for k, module, path in zip(e.MODELS, (f.g, f, f), e.FILES, strict=True)
    }
    require(
        report["weights"]
        == {k: e.legacy.digest(path) for k, path in zip(e.MODELS, e.FILES, strict=True)},
        "Checkpoint changed",
    )
    tasks = []
    for (family, row), base in zip(e.trials(), e.ge.read(source), strict=True):
        require(
            (family, row["id"], row["prompt"]) == (base["group"], base["id"], base["prompt"]),
            "Changed trial",
        )
        tasks.append((family, row, base))
    probe = f.OUT / "axis-probe.jsonl"
    for row in e.ge.read(probe):
        f.labels(row)
        a = {k: e.ge.predict(m, row["prompt"]) for k, m in models.items()}
        tasks.append(("axis_probe", row, e.evaluate(("axis_probe", row, a))))
    with ProcessPoolExecutor(args.jobs, initializer=worker) as pool:
        rows = list(pool.map(assess, tasks))
    groups = {
        k: totals([r for r in rows if r["group"] == k])
        for k in dict.fromkeys(r["group"] for r in rows)
    }
    result = dict(
        baseline_sha256=report["scores_sha256"],
        probe_sha256=e.legacy.digest(probe),
        original_suite=totals([r for r in rows if r["group"] != "axis_probe"]),
        groups=groups,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "axis-scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.output / "axis-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["original_suite"], groups["axis_probe"])


if __name__ == "__main__":
    main()
