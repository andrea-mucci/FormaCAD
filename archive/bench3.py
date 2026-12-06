"""Rerun the fixed Gen-2 comparison with Gen-3 and independently replay programs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from pathlib import Path
import torch
from . import bench2 as b, gen2, gen3
from .hybrid_native import require

OUT = b.ROOT / "results/gen3"
FILES = (*b.FILES, "links3.pt", "segment3.pt", "formula3.pt")
MODELS = ("gen2", "strict", "hybrid")
FIELDS = (*b.FIELDS, "pipeline", "segments", "comparison")


def weights():
    return {f: b.digest(b.ROOT / "weights" / f) for f in FILES}


@cache
def load(name):
    torch.set_num_threads(1)
    return gen2.load() if name == "gen2" else gen3.load(strict=name == "strict")


def predict(model, prompt):
    try:
        a = model.inspect(prompt)
    except ValueError as e:
        return dict(error=str(e))
    if a.get("route") == "generated":
        require(gen2.replay(a) == a["request"], "Generated program does not reproduce its request")
    return {k: a[k] for k in FIELDS if k in a}


def infer(prompt):
    return {m: predict(load(m), prompt) for m in MODELS}


def stats(rows):
    result = dict(n=len(rows))
    for m in MODELS:
        counts = Counter()
        methods = Counter()
        for r in rows:
            a = r["predictions"][m]
            passed = r["scores"][m]["all_states"]
            old = r["scores"]["gen2"]["all_states"]
            returned = "request" in a
            counts["pass"] += passed
            counts["rejected"] += not returned
            counts["wrong"] += returned and not passed
            counts["gained"] += passed and not old
            counts["lost"] += old and not passed
            counts["segmented"] += a.get("pipeline") == "segmented"
            counts["replayed"] += a.get("route") == "generated"
            counts["disagreed"] += a.get("comparison", {}).get("agreement") is False
            methods.update(x.get("method", x["kind"]) for x in a.get("generated", []))
        result[m] = dict(counts, methods=dict(methods))
    return result


def totals(rows):
    suites = defaultdict(list)
    groups = defaultdict(list)
    for r in rows:
        suites[r["suite"]].append(r)
        groups[r["suite"] + "/" + r["group"]].append(r)
    return dict(
        suites={k: stats(v) for k, v in suites.items()},
        groups={k: stats(v) for k, v in groups.items()},
    )


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def baseline(rows):
    previous = json.loads((b.OUT / "summary.json").read_text())
    path = b.OUT / "scores.jsonl"
    require(
        b.digest(path) == previous["scores_sha256"]
        and b.fingerprint(rows) == previous["trials_sha256"],
        "Gen-2 comparison changed",
    )
    return b.read(path)


def run(out, jobs, verify):
    rows = list(b.trials())
    old = baseline(rows)
    manifest = dict(weights=weights(), trials_sha256=b.fingerprint(rows))
    out.mkdir(parents=True, exist_ok=True)
    records = out / "scores.jsonl"
    report = out / "summary.json"
    if verify:
        saved = json.loads(report.read_text())
        require(
            all(saved[k] == v for k, v in manifest.items())
            and saved["scores_sha256"] == b.digest(records),
            "Inputs or scores changed",
        )
        checked = b.read(records)
    else:
        require(not records.exists() and not report.exists(), "Use a fresh output directory")
    with ProcessPoolExecutor(jobs) as pool:
        for i, (r, a) in enumerate(
            zip(rows, pool.map(infer, (r["prompt"] for r in rows), chunksize=6), strict=True)
        ):
            require(
                b.decisions(a["gen2"]) == b.decisions(old[i]["predictions"]["hybrid"]),
                f"Changed Gen-2 decision {b.key(r)}",
            )
            r["predictions"] = a
            if verify:
                require(
                    all(
                        b.decisions(checked[i][k]) == b.decisions(v)
                        for k, v in b.metadata(r).items()
                    ),
                    f"Changed prediction {b.key(r)}",
                )
            if i % 100 == 0:
                print(i, flush=True)
    if not verify:
        checked = b.score(rows, out, jobs, True, b.fingerprint([manifest, rows]))
    for r, v in zip(checked, old, strict=True):
        require(
            b.key(r) == b.key(v)
            and r["scores"]["gen2"]["all_states"] == v["scores"]["hybrid"]["all_states"],
            f"Changed Gen-2 geometry outcome {b.key(r)}",
        )
    summary = manifest | totals(checked)
    if verify:
        require(saved == summary | dict(scores_sha256=b.digest(records)), "Summary mismatch")
        print("Verified decisions, generated programs, hashes and totals")
    else:
        records.write_text(
            "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in checked)
        )
        dump(report, summary | dict(scores_sha256=b.digest(records)))
        (out / "partial.jsonl").unlink(missing_ok=True)
    for k, v in summary["suites"].items():
        print(k, v["n"], {m: v[m]["pass"] for m in MODELS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.output, a.jobs, a.verify)
