"""Paired evaluation of the previous model and two matched training runs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import torch
from . import (
    frame as f,
    frame_data,
    general as g,
    general_eval as ge,
    unified_eval as ev,
    unified_transfer as legacy,
)
from .hybrid_data import worker
from .hybrid_native import require

MODELS = ("previous", "cnn", "transformer")
FILES = (g.WEIGHTS, f.CONTROL, f.WEIGHTS)


def trials():
    for family, row, _ in legacy.sources():
        yield family, row
    for row in ge.trials():
        yield row["split"], row
    for row in frame_data.data():
        if row["split"] == "frames":
            yield "frames", row
    for name in ("independent", "reflections"):
        for row in ge.read(f.OUT / (name + ".jsonl")):
            yield name, row


def signature(a):
    return json.dumps(
        [a.get("request"), [b["parameter"] for b in a.get("bindings", [])]], sort_keys=True
    )


def evaluate(task):
    family, row, predictions = task
    refs = None if family in legacy.ORACLES else ev.references(row)
    cache = {}
    scores = {}
    for name, a in predictions.items():
        key = signature(a)
        if key not in cache:
            if family in legacy.ORACLES:
                s = legacy.score((family, row, {}, a if "request" in a else None, a.get("error")))
                cache[key] = dict(
                    nominal=s["nominal"],
                    all_states=s["both"],
                    errors=[v for k, v in s.items() if k.endswith("_error")],
                )
            else:
                cache[key] = ev.assess((row, a), refs=refs, include_raw=False)["final"]
        scores[name] = cache[key]
    return dict(
        group=family,
        id=row["id"],
        prompt=row["prompt"],
        target=row["request"],
        states=1 + len(row["request"]["edits"]),
        scores=scores,
        predictions=predictions,
    )


def stats(rows):
    result = dict(n=len(rows), states=sum(r["states"] for r in rows))
    for model in MODELS:
        c = Counter()
        for r in rows:
            s = r["scores"][model]
            a = r["predictions"][model]
            ok = s["all_states"]
            c["pass"] += ok
            c["nominal"] += s["nominal"]
            c["rejected"] += "request" not in a
            c["questions"] += bool(a.get("questions"))
            c["wrong_without_question"] += not ok and "request" in a and not a.get("questions")
            for t in a.get("trace", []):
                if t["reference"]:
                    c["parent_labels"] += 1
                    c["parent_head_agreement"] += t["reference"] == t["neural"]["parent"]
        result[model] = dict(c)
    result["transformer_only_vs_cnn"] = sum(
        r["scores"]["transformer"]["all_states"] and not r["scores"]["cnn"]["all_states"]
        for r in rows
    )
    result["cnn_only_vs_transformer"] = sum(
        r["scores"]["cnn"]["all_states"] and not r["scores"]["transformer"]["all_states"]
        for r in rows
    )
    return result


def pairs(rows, group):
    group_rows = [r for r in rows if r["group"] == group]
    return {
        m: sum(
            a["scores"][m]["all_states"] and b["scores"][m]["all_states"]
            for a, b in zip(group_rows[::2], group_rows[1::2], strict=True)
        )
        for m in MODELS
    }


def freeze(module, path, rows):
    model = module.load(path)
    start = time.monotonic()
    predictions = [ge.predict(model, r["prompt"]) for _, r in rows]
    return predictions, time.monotonic() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--verify", action="store_true", help="Replay all predictions against a saved benchmark"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = list(trials())
    require(len(set((k, r["id"]) for k, r in rows)) == len(rows), "Repeated benchmark ID")
    manifest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    hashes = {k: legacy.digest(path) for k, path in zip(MODELS, FILES, strict=True)}
    records = args.output / "scores.jsonl"
    summary = args.output / "summary.json"
    if not args.verify:
        args.output.mkdir(parents=True, exist_ok=True)
        require(
            not records.exists() and not summary.exists(), "Choose a fresh benchmark destination"
        )
    preds = {}
    seconds = {}
    for k, path, module in zip(MODELS, FILES, (g, f, f), strict=True):
        preds[k], seconds[k] = freeze(module, path, rows)
        print(k, len(rows), round(seconds[k], 2), "seconds", flush=True)
    tasks = [
        (family, row, {k: v[i] for k, v in preds.items()}) for i, (family, row) in enumerate(rows)
    ]
    if args.verify:
        report = json.loads(summary.read_text())
        require(
            report["weights"] == hashes
            and report["trials_sha256"] == manifest
            and report["scores_sha256"] == legacy.digest(records),
            "Changed evidence",
        )
        saved = ge.read(records)
        for (family, row, pred), s in zip(tasks, saved, strict=True):
            require((family, row["id"]) == (s["group"], s["id"]), "Trial order changed")
            for k, a in pred.items():
                b = s["predictions"][k]
                require(
                    signature(a) == signature(b)
                    and a.get("questions") == b.get("questions")
                    and a.get("error") == b.get("error"),
                    "Prediction mismatch " + row["id"],
                )
        require(stats(saved) == report["overall"], "Totals changed")
        print("Verified predictions and totals")
        return
    from concurrent.futures import as_completed

    partial = args.output / "partial.jsonl"
    stamp = hashlib.sha256(
        json.dumps([manifest, hashes, preds], sort_keys=True).encode()
    ).hexdigest()
    done = {}
    if partial.exists():
        for entry in ge.read(partial):
            require(entry["stamp"] == stamp, "Changed inputs. Choose a fresh output directory.")
            done[entry["index"]] = entry["result"]
    failures = []
    with ProcessPoolExecutor(args.jobs, initializer=worker) as pool, partial.open("a") as log:
        jobs = {
            pool.submit(evaluate, tasks[i]): i for i in reversed(range(len(tasks))) if i not in done
        }
        for job in as_completed(jobs):
            i = jobs[job]
            try:
                done[i] = job.result()
            except Exception as exc:
                failures.append((tasks[i][1]["id"], repr(exc)))
                print(failures[-1], flush=True)
                continue
            print(json.dumps(dict(stamp=stamp, index=i, result=done[i])), file=log, flush=True)
    require(not failures, str(failures))
    results = [done[i] for i in range(len(tasks))]
    old = {(r["family"], r["id"]): r["both"] for r in ge.read(g.OUT / "transfer.jsonl")}
    old.update(
        {(r["split"], r["id"]): r["final"]["all_states"] for r in ge.read(g.OUT / "scores.jsonl")}
    )
    for r in results:
        key = r["group"], r["id"]
        if key in old:
            require(
                old.pop(key) == r["scores"]["previous"]["all_states"],
                "Baseline changed " + str(key),
            )
    require(not old, "Missing earlier trials")
    records.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in results))
    report = dict(
        trials_sha256=manifest,
        weights=hashes,
        scores_sha256=legacy.digest(records),
        prediction_seconds=seconds,
        overall=stats(results),
        groups={
            k: stats([r for r in results if r["group"] == k])
            for k in dict.fromkeys(r["group"] for r in results)
        },
        complete_pairs={k: pairs(results, k) for k in ("blind", "reflections")},
    )
    summary.write_text(json.dumps(report, indent=2) + "\n")
    partial.unlink()
    print(report["overall"])


if __name__ == "__main__":
    main()
