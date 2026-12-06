"""Compare editable geometry and feature references with and without cross-operation attention."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from . import axis_check, frame_eval as e
from .hybrid_data import worker
from .hybrid_native import require

AXIS_DIGEST = "5fc6456a53b0357cfa638dc08113c7a887b9caa7df8cb058ad3accae943241f7"
MODELS = ("cnn", "transformer", "ablation", "symbolic", "context")


def trials():
    from . import context_data

    yield from e.trials()
    for row in e.ge.read(e.f.OUT / "axis-probe.jsonl"):
        yield "axis_probe", row
    for row in context_data.data("context"):
        yield "context_" + row["group"], row


def links(request):
    return {
        str(i): f["parent"] for i, f in enumerate(request.get("features", []), 1) if "parent" in f
    }


def predict(model, prompt):
    proposal = e.ge.predict(model, prompt)
    if hasattr(model, "pointers"):
        # Separate first-parse diagnostic, including rejected proposals. Never feed
        # the reference graph to either the parser or the pointer head.
        try:
            proposal["raw_pointers"] = {str(i): j for i, j in model.pointers(prompt).items()}
        except ValueError as exc:
            proposal.update(raw_pointers={}, pointer_error=str(exc))
    return proposal


def metadata(group, row):
    context = group.startswith("context_")
    return dict(
        group=group,
        id=row["id"],
        prompt=row["prompt"],
        target=row["request"],
        states=1 + len(row["request"]["edits"]),
        pair=row["pair"] if context else None,
        relation=row["relation"] if context else None,
    )


def cached(tasks):
    """Reuse only verified frame-suite targets, requests and ordered parameter bindings."""
    root = e.f.OUT
    baseline = json.loads((root / "summary.json").read_text())
    axis = json.loads((root / "axis-summary.json").read_text())
    history = [t for t in tasks if not t[0].startswith("context_")]
    original = [(g, r) for g, r, _ in history if g != "axis_probe"]
    probe = root / "axis-probe.jsonl"
    require(
        sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
        == baseline["trials_sha256"]
        and e.legacy.digest(root / "scores.jsonl")
        == axis["baseline_sha256"]
        == baseline["scores_sha256"]
        and e.legacy.digest(probe) == axis["probe_sha256"]
        and [r for g, r, _ in history if g == "axis_probe"] == e.ge.read(probe),
        "Changed frame benchmark inputs",
    )
    saved = iter(e.ge.read(root / "scores.jsonl"))
    reuse = {}
    for task, change in zip(history, e.ge.read(root / "axis-scores.jsonl"), strict=True):
        group, row, predictions = task
        base = change["probe"] if group == "axis_probe" else next(saved)
        key = group, row["id"]
        require(
            key == (base["group"], base["id"]) == (change["group"], change["id"]),
            "Changed historical order",
        )
        old = base["predictions"] | change["changes"]
        scores = {e.signature(old[k]): change["after"][k] for k in ("cnn", "transformer")}
        if all(e.signature(a) in scores for a in predictions.values()):
            reuse[key] = finish(
                task, {k: scores[e.signature(a)] for k, a in predictions.items()}, reused=True
            )
    return reuse


def evaluate(task):
    return finish(task, e.evaluate(task)["scores"])


def finish(task, scores, reused=False):
    group, row, predictions = task
    # frame_eval shares geometry only inside one task for identical requests
    # and ordered edit bindings. Preserve distinct refusal reasons per model.
    result = dict(predictions=predictions, scores=scores, reused_frame=reused)
    for name, proposal in predictions.items():
        if "request" not in proposal:
            result["scores"][name] = dict(nominal=False, all_states=False, error=proposal["error"])
    result.update(metadata(group, row))
    return result


def stats(rows, seeds=()):
    pairs = defaultdict(list)
    for r in rows:
        if r["pair"] is not None:
            pairs[r["group"], r["pair"]].append(r)
    require(all(len(p) == 2 for p in pairs.values()), "Incomplete counterfactual pair")
    result = dict(
        n=len(rows),
        states=sum(r["states"] for r in rows),
        pairs=len(pairs),
        parents=sum(len(links(r["target"])) for r in rows),
    )
    for m in (*MODELS, *seeds):
        c = dict(
            nominal=0,
            rejected=0,
            questions=0,
            wrong_without_question=0,
            gains=0,
            losses=0,
            parent_correct=0,
            pointer_returned=0,
            pointer_correct=0,
            edit_failures=0,
        )
        c["pass"] = 0
        for r in rows:
            a = r["predictions"][m]
            s = r["scores"][m]
            ok = s["all_states"]
            baseline = r["scores"]["cnn"]["all_states"]
            c["pass"] += ok
            c["nominal"] += s["nominal"]
            c["edit_failures"] += s["nominal"] and not ok
            c["gains"] += ok and not baseline
            c["losses"] += baseline and not ok
            c["rejected"] += "request" not in a
            c["questions"] += bool(a.get("questions"))
            c["wrong_without_question"] += not ok and "request" in a and not a.get("questions")
            raw = a.get("raw_pointers", {})
            decoded = links(a.get("request", {}))
            for child, parent in links(r["target"]).items():
                c["pointer_returned"] += child in raw
                c["pointer_correct"] += raw.get(child) == parent
                c["parent_correct"] += decoded.get(child) == parent
        c["complete_pairs"] = sum(
            all(r["scores"][m]["all_states"] for r in p) for p in pairs.values()
        )
        result[m] = c
    for other in MODELS[:-1]:
        pairs_ok = [
            (r["scores"]["context"]["all_states"], r["scores"][other]["all_states"]) for r in rows
        ]
        result["context_vs_" + other] = dict(
            gains=sum(a and not b for a, b in pairs_ok),
            losses=sum(b and not a for a, b in pairs_ok),
        )
    return result


def totals(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    contextual = [r for r in rows if r["pair"] is not None]
    seeds = [k for k in contextual[0]["scores"] if k.startswith("seed_")]
    expanded = stats(contextual, seeds)
    return dict(
        seeds={k: expanded[k] for k in seeds},
        overall=stats(rows),
        historical=stats([r for r in rows if r["pair"] is None and r["group"] != "axis_probe"]),
        axis_probe=stats(groups["axis_probe"]),
        contextual=stats([r for r in rows if r["pair"] is not None]),
        groups={k: stats(v) for k, v in groups.items()},
    )


def check_baselines(rows):
    saved = e.ge.read(e.f.OUT / "axis-scores.jsonl")
    historical = [r for r in rows if r["pair"] is None]
    for old, new in zip(saved, historical, strict=True):
        require((old["group"], old["id"]) == (new["group"], new["id"]), "Changed historical trial")
        for m in ("cnn", "transformer"):
            for k in ("nominal", "all_states"):
                require(
                    old["after"][m][k] == new["scores"][m][k],
                    f"Baseline changed {new['id']} {m} {k}",
                )


def decision(a):
    # Permit tiny CPU differences in logits while checking every exported choice.
    keys = ("request", "bindings", "questions", "error", "raw_pointers", "pointer_error")
    return json.dumps([a.get(k) for k in keys], sort_keys=True)


def verify(tasks, rows):
    for (group, row, pred), saved in zip(tasks, rows, strict=True):
        require(
            all(saved[k] == v for k, v in metadata(group, row).items()),
            "Changed trial " + row["id"],
        )
        for m, a in pred.items():
            require(
                decision(a) == decision(saved["predictions"][m]),
                f"Changed prediction {row['id']} {m}",
            )


def main():
    from . import context

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--weights", type=Path, default=context.WEIGHTS)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Replay decisions and totals without rebuilding solids",
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=[613, 614, 615],
        help="Additional context checkpoints on the new paired suite only. Pass no values to disable.",
    )
    p.add_argument(
        "--reuse-frame",
        action="store_true",
        help="Reuse checked frame geometry only for identical historical targets, requests and edit bindings",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    records = args.output / "scores.jsonl"
    summary = args.output / "summary.json"
    if not args.verify:
        args.output.mkdir(parents=True, exist_ok=True)
        require(not records.exists() and not summary.exists(), "Choose a fresh benchmark directory")
    require(
        e.legacy.digest(e.f.OUT / "axis-scores.jsonl") == AXIS_DIGEST, "Changed historical outcomes"
    )
    rows = list(trials())
    require(len({(g, r["id"]) for g, r in rows}) == len(rows), "Repeated trial ID")
    seed_paths = {
        f"seed_{seed}": args.weights.with_name(f"{args.weights.stem}-{seed}.pt")
        for seed in args.seeds
    }
    manifest = dict(
        seed_weights={k: e.legacy.digest(path) for k, path in seed_paths.items()},
        trials_sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        weights={
            k: e.legacy.digest(f)
            for k, f in dict(cnn=e.f.CONTROL, transformer=e.f.WEIGHTS, context=args.weights).items()
        },
    )
    if args.verify:
        report = json.loads(summary.read_text())
        require(
            all(report[k] == v for k, v in manifest.items())
            and report["scores_sha256"] == e.legacy.digest(records),
            "Benchmark inputs or evidence changed",
        )
    models = dict(
        cnn=axis_check.Checked(e.f.CONTROL),
        transformer=axis_check.Checked(e.f.WEIGHTS),
        ablation=context.load(args.weights, ablate=True),
        symbolic=context.load(args.weights, symbolic=True),
        context=context.load(args.weights),
    )
    predictions, seconds = {}, {}
    for name, model in models.items():
        start = time.monotonic()
        predictions[name] = [predict(model, r["prompt"]) for _, r in rows]
        seconds[name] = time.monotonic() - start
        print(name, len(rows), round(seconds[name], 2), "seconds including diagnostics", flush=True)
    tasks = [(g, r, {k: v[i] for k, v in predictions.items()}) for i, (g, r) in enumerate(rows)]
    for name, path in seed_paths.items():
        same = manifest["seed_weights"][name] == manifest["weights"]["context"]
        model = None if same else context.load(path)
        for group, row, pred in tasks:
            if group.startswith("context_"):
                pred[name] = pred["context"] if same else predict(model, row["prompt"])
    if args.verify:
        results = e.ge.read(records)
        require(
            sum(r["reused_frame"] for r in results) == report["reused_frame_cases"],
            "Changed reuse count",
        )
        verify(tasks, results)
        check_baselines(results)
        require(all(report[k] == v for k, v in totals(results).items()), "Changed benchmark totals")
        print("Verified decisions, historical scores and totals")
        return
    done = cached(tasks) if args.reuse_frame else {}
    reused = len(done)
    pending = [t for t in tasks if (t[0], t[1]["id"]) not in done]
    print(reused, "historical cases reused,", len(pending), "to rebuild", flush=True)
    with ProcessPoolExecutor(args.jobs, initializer=worker) as pool:
        for i, r in enumerate(pool.map(evaluate, pending), 1):
            done[r["group"], r["id"]] = r
            if i % 50 == 0:
                print(i, "geometry cases scored", flush=True)
    results = [done[g, r["id"]] for g, r in rows]
    check_baselines(results)
    stats_by_suite = totals(results)
    records.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in results))
    report = dict(
        **manifest,
        reused_frame_cases=reused,
        scores_sha256=e.legacy.digest(records),
        prediction_and_diagnostic_seconds=seconds,
        **stats_by_suite,
    )
    summary.write_text(json.dumps(report, indent=2) + "\n")
    for suite in ("historical", "axis_probe", "contextual", "overall"):
        x = report[suite]
        print(suite, x["n"], {k: x[k]["pass"] for k in MODELS})


if __name__ == "__main__":
    main()
