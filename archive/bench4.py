"""Score Gen-4 against frozen Gen-3 cases and independently authored placement probes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from . import bench2 as b, bench3, bench4_cases, blind3, constraints2, frame_eval, gen3, transfer2
from .hybrid_native import require

FROZEN = {
    "summary.json": "0ee1360315ff1c21c636aaa80cdb6fd99f0c357700d1dcc0f6fb671265d6d9a1",
    "scores.jsonl": "6d14391ea7983bb430ef828d20ab3e064d93740d5c81803ad7e25be671309626",
    "blind.json": "d133074f97fdf84a5e528d16726b7abf0356b66d9f0e1395aac12f6519845573",
    "linear.json": "ee57a0213558ca03f2be04a313b6d3e15538f77769dd2df1e81e34b9703becde",
    "transfer.json": "285e3891a82b025506459c47bb36fba3dee22b088734e4395df362067d6f0804",
}
PROBES = "dbd63eb43225999c89b7f48b527cc8291a5097b14f2ac903be42809d657ebc60"
MODELS = ("gen3", "gen4")
FIELDS = (
    "route",
    "pipeline",
    "segments",
    "request",
    "bindings",
    "questions",
    "warnings",
    "error",
    "generated",
    "program",
    "program_inputs",
    "feature_spec",
    "finish_spec",
    "stock_text",
    "selection",
    "clarification",
    "geometry",
)


def read(path):
    return json.loads(path.read_text())


def cases():
    root = bench3.OUT
    require(all(b.digest(root / k) == v for k, v in FROZEN.items()), "Gen-3 evidence changed")
    base = list(b.trials())
    require(
        b.fingerprint(base) == read(root / "summary.json")["trials_sha256"],
        "Changed comparison cases",
    )
    for r, s in zip(base, b.read(root / "scores.jsonl"), strict=True):
        require(all(s[k] == v for k, v in b.metadata(r).items()), "Old case mismatch")
        yield r | dict(old=s["predictions"]["hybrid"], prior=s["scores"]["hybrid"])
    for suite, inputs in [("blind", blind3.inputs()), ("linear", list(constraints2.cases()))]:
        for r, s in zip(inputs, read(root / (suite + ".json"))["rows"], strict=True):
            require(
                all(r[k] == s[k] for k in ("id", "group", "prompt", "target")),
                "Changed constraint case",
            )
            yield {
                k: v for k, v in s.items() if k not in ("predictions", "scores", "checks")
            } | dict(suite=suite, old=s["predictions"]["hybrid"], prior=s["scores"]["hybrid"])
    for r, s in zip(transfer2.cases(), read(root / "transfer.json")["cases"], strict=True):
        require(all(s[k] == v for k, v in r.items()), "Changed transfer case")
        yield dict(
            suite="transfer",
            group="upstream",
            id=r["name"],
            prompt=r["prompt"],
            target=dict(source=r["name"], sha256=s["sha256"], edits=r["edits"]),
            source=r,
            prior=s["predictions"]["hybrid"],
        )
    probes = list(bench4_cases.cases())
    require(b.fingerprint(probes) == PROBES, "Changed probes")
    for r in probes:
        yield dict(suite="probes", **r)


def metadata(r):
    return {k: v for k, v in r.items() if k not in ("source", "old", "prior")}


def compact(a):
    result = {k: a[k] for k in FIELDS if k in a}
    if "candidates" in a:
        result["candidates"] = [
            {
                k: c[k]
                for k in (
                    "id",
                    "geometry",
                    "source",
                    "request",
                    "bindings",
                    "initial_rank",
                    "questions",
                    "route",
                    "support",
                )
                if k in c
            }
            for c in a["candidates"]
        ]
    return result


@cache
def load(name):
    torch.set_num_threads(1)
    if name == "gen3":
        return gen3.load()
    from . import gen4

    return gen4.load(guard=name != "pre_guard")


def predict(name, prompt):
    try:
        return compact(load(name).inspect(prompt))
    except ValueError as exc:
        return dict(error=str(exc))


def old_prediction(prompt):
    return predict("gen3", prompt)


def check_old(row, a):
    if "old" in row:
        require(
            b.decisions(compact(row["old"])) == b.decisions(a),
            f"Gen-3 prediction changed {b.key(row)}",
        )


def baseline(rows, path, jobs):
    require(not path.exists(), "Use a fresh baseline file")
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(jobs, initializer=b.worker) as pool, path.open("w") as out:
        for i, (r, a) in enumerate(
            zip(
                rows,
                pool.map(old_prediction, (r["prompt"] for r in rows), chunksize=3),
                strict=True,
            )
        ):
            check_old(r, a)
            print(
                json.dumps(dict(key=b.key(r), prediction=a), allow_nan=False), file=out, flush=True
            )
            if i % 200 == 0:
                print("Gen-3", i, flush=True)


def choices_match(r, a):
    """A question must expose two distinct, correctly bound answer graphs."""
    q = a.get("clarification") or {}
    options = q.get("options", [])
    ids = {o["id"] for o in options if o.get("label")}
    matched = []
    for wanted in r["choices"]:
        found = []
        for c in a.get("candidates", []):
            if (
                c["id"] in ids
                and c["request"] == wanted | dict(edits=[])
                and [x["parameter"] for x in c["bindings"]] == blind3.names(wanted)
            ):
                found.append(c["id"])
        matched.append(found)
    passed = bool(
        q.get("question")
        and q.get("required")
        and all(matched)
        and len({o.get("label") for o in options}) >= 2
    )
    return dict(all_states=passed, matched_options=matched)


def probe_refs(t):
    return b.geometry.references(dict(id="placement", request=t))


def measure(r, a, refs):
    suite = r["suite"]
    if suite == "probes" and r["group"] == "ask":
        return choices_match(r, a)
    if suite == "transfer":
        score = transfer2.score(SimpleNamespace(inspect=lambda _: a), r["source"], refs)
        return score | dict(all_states=score["ok"])
    if r["target"] is None:
        return dict(all_states="request" not in a)
    if "request" not in a:
        return dict(all_states=False)
    if suite == "probes":
        return blind3.assess(r["target"], refs, a)
    if suite == "blind":
        return blind3.assess(r["target"], blind3.references(r["layout"], r["target"])[0], a)
    if suite == "linear":
        # The prior check rebuilt every reference state. Retain its exact graph criterion.
        return dict(all_states=a["request"] == r["target"] | dict(edits=[]))
    if suite == "historical":
        return frame_eval.evaluate((r["group"], r["source"], {"new": a}))["scores"]["new"]
    return b.group_score([r | dict(predictions={"new": a})])[0]["scores"]["new"]


def reference(r, sources):
    if r["suite"] == "transfer":
        path = sources / r["id"]
        require(transfer2.fingerprint(path) == r["target"]["sha256"], "Changed external source")
        return transfer2.references(r["source"], path)
    if r["suite"] == "probes":
        if r["target"] is not None:
            return probe_refs(r["target"])
        if r["group"] == "ask":
            a, both = [probe_refs(t) for t in r["choices"]]
            require(
                not b.geometry.compare_shapes(a[0], both[0])["ok"], "Question has identical answers"
            )
    return None


def score(task, reuse=None):
    r, predictions, sources = task
    refs = reference(r, sources)
    cache = {}
    if "old" in r and "request" in r["old"]:
        cache[frame_eval.signature(r["old"])] = r["prior"]
    old_keys = set(cache)
    previous = {}
    if (
        reuse
        and reuse.exists()
        and r["suite"]
        in ("historical", "operations", "language", "links", "affine", "blind", "linear")
        and r["target"] is not None
    ):
        prior = read(reuse)
        require(all(prior[k] == v for k, v in metadata(r).items()), "Different geometry reference")
        saved = prior["predictions"]["gen4"]
        if "request" in saved:
            cache.setdefault(frame_eval.signature(saved), prior["scores"]["gen4"])
            verdict = {v["id"]: v["correct"] for v in prior["alternatives"]}
            for candidate in saved.get("candidates", []):
                previous[frame_eval.signature(candidate)] = verdict[candidate["id"]]

    def evaluate(a):
        if "request" not in a or r["group"] == "ask":
            return measure(r, a, refs)
        k = frame_eval.signature(a)
        if k not in cache:
            cache[k] = measure(r, a, refs)
        return cache[k]

    scores = {m: evaluate(a) for m, a in predictions.items()}
    if "prior" in r:
        k = "ok" if r["suite"] == "transfer" else "all_states"
        require(scores["gen3"]["all_states"] == r["prior"][k], f"Changed baseline {b.key(r)}")
    a = predictions["gen4"]
    alternatives = []
    if r["group"] != "ask" and r["target"] is not None:
        for c in a.get("candidates", []):
            key = frame_eval.signature(c)
            correct = previous[key] if key in previous else evaluate(c)["all_states"]
            alternatives.append(dict(id=c["id"], correct=correct))
    reused = "request" in a and frame_eval.signature(a) in old_keys
    return metadata(r) | dict(
        predictions=predictions, scores=scores, alternatives=alternatives, reused=reused
    )


def stats(rows):
    result = dict(n=len(rows))
    for m in MODELS:
        c = Counter()
        sources = Counter()
        for r in rows:
            a = r["predictions"][m]
            ok = r["scores"][m]["all_states"]
            old = r["scores"]["gen3"]["all_states"]
            returned = "request" in a
            question = bool(a.get("clarification"))
            selection = a.get("selection", {})
            c["pass"] += ok
            c["wrong"] += returned and not ok
            c["rejected"] += not returned
            c["gained"] += ok and not old
            c["lost"] += old and not ok
            c["clarified"] += question
            c["question_pass"] += question and ok
            c["wrong_without_clarification"] += returned and not ok and not question
            c["distinct"] += selection.get("distinct", 0)
            c["multiple"] += selection.get("distinct", 0) > 1
            c["invalid"] += selection.get("invalid", 0)
            c["edit_failures"] += selection.get("edit_failures", 0)
            c["geometry_changed"] += bool(selection.get("geometry_changed"))
            c["changed_pass"] += bool(selection.get("geometry_changed")) and ok
            c["alternative_recovery"] += (
                m == "gen4" and not ok and any(x["correct"] for x in r["alternatives"])
            )
            c["reused"] += m == "gen4" and r["reused"]
            if returned:
                sources[selection.get("source", a.get("pipeline", "other"))] += 1
        result[m] = dict(c, sources=dict(sources))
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


def infer(task, pre_guard=False):
    r, prior = task
    a = prior or predict("gen3", r["prompt"])
    check_old(r, a)
    return dict(gen3=a, gen4=predict("pre_guard" if pre_guard else "gen4", r["prompt"]))


def run(args):
    rows = list(cases())
    require(len(set(map(b.key, rows))) == len(rows), "Duplicate case")
    if args.make_baseline:
        baseline(rows, args.make_baseline, args.jobs)
        return
    root = args.output
    require(root is not None, "Specify --output")
    root.mkdir(parents=True, exist_ok=True)
    records = root / "scores.jsonl"
    report = root / "summary.json"
    weights = bench3.weights()
    weights["human4.pt"] = b.digest(b.ROOT / "weights/human4.pt")
    manifest = dict(
        weights=weights,
        gen3=FROZEN,
        probes_sha256=PROBES,
        trials_sha256=b.fingerprint([metadata(r) for r in rows]),
    )
    if args.pre_guard:
        manifest["pre_guard"] = True
    if args.verify:
        saved = read(report)
        require(
            all(saved[k] == v for k, v in manifest.items())
            and b.digest(records) == saved["scores_sha256"],
            "Changed inputs or scores",
        )
        checked = b.read(records)
    else:
        require(args.sources is not None, "Supply the seven original files with --sources")
        require(not records.exists() and not report.exists(), "Choose a fresh directory")
    previous = [None] * len(rows)
    if args.baseline:
        for i, (r, s) in enumerate(zip(rows, b.read(args.baseline), strict=True)):
            require(list(b.key(r)) == s["key"], "Changed baseline order")
            previous[i] = s["prediction"]
    # Prioritize the slow upstream imports. Stream completed rows to a temporary file.
    order = sorted(range(len(rows)), key=lambda i: rows[i]["suite"] != "transfer")
    out = {}
    partial = root / "bench4-partial.jsonl"
    checkout = Path(__file__).resolve().parents[1]
    source_hashes = {p.name: b.digest(p) for p in (checkout / "cadbench").glob("*.py")}
    source_hashes.update(
        {str(p.relative_to(checkout)): b.digest(p) for p in (checkout / "formacad").rglob("*.py")}
    )
    stamp = b.fingerprint([manifest, previous, source_hashes])
    if not args.verify and partial.exists():
        for x in b.read(partial):
            require(x["stamp"] == stamp, "Changed partial run inputs")
            out[x["index"]] = x["row"]
    errors = []
    order = [i for i in order if i not in out]
    with ProcessPoolExecutor(args.jobs, initializer=b.worker) as pool:
        # Top-level worker supports both fork and spawn.
        pending = {
            pool.submit(
                process,
                (
                    rows[i],
                    previous[i],
                    args.verify,
                    args.sources,
                    args.pre_guard,
                    args.reuse_dir / f"{i}.json" if args.reuse_dir else None,
                ),
            ): i
            for i in order
        }
        for n, future in enumerate(as_completed(pending), 1):
            i = pending[future]
            try:
                v = future.result()
            except Exception as exc:
                import traceback

                traceback.print_exc()
                errors.append((b.key(rows[i]), str(exc)))
                continue
            if args.verify:
                expected = metadata(rows[i]) | dict(predictions=v)
                require(
                    b.decisions(expected) == b.decisions({k: checked[i][k] for k in expected}),
                    f"Changed decision {b.key(rows[i])}",
                )
            else:
                out[i] = v
                with partial.open("a") as f:
                    print(json.dumps(dict(stamp=stamp, index=i, row=v), allow_nan=False), file=f)
            if n % 50 == 0:
                print(n, "cases complete", flush=True)
    require(not errors, f"Failed cases {errors[:8]}")
    if args.verify:
        require(len(checked) == len(rows), "Changed row count")
    else:
        checked = [out[i] for i in range(len(rows))]
        records.write_text(
            "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in checked)
        )
    result = manifest | totals(checked) | dict(scores_sha256=b.digest(records))
    if args.verify:
        require(saved == result, "Changed summary")
        print("Verified predictions, hashes and totals")
    else:
        bench3.dump(report, result)
        partial.unlink(missing_ok=True)
    for k, v in result["suites"].items():
        print(k, v["n"], {m: v[m]["pass"] for m in MODELS})


def process(task):
    row, old, verify, sources, pre_guard, reuse = task
    prediction = infer((row, old), pre_guard)
    return prediction if verify else score((row, prediction, sources), reuse)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--sources", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--pre-guard",
        action="store_true",
        help="Reproduce the original Gen-4 comparison before the explicit evidence correction",
    )
    p.add_argument("--make-baseline", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument(
        "--reuse-dir",
        type=Path,
        help="Trusted prior geometry rows by index, checked against identical case and proposal signatures",
    )
    run(p.parse_args())
