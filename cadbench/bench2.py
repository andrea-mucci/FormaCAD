"""Compare the released Gen-1 pipeline, generated operations and hybrid routing."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from . import bench2_cases, context_eval as history, context_links, frame_eval, gen_affine, gen_eval
from . import unified_eval as geometry
from .hybrid_data import worker
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen2"
MODELS = ("gen1", "strict", "hybrid")
FILES = ("frame-cnn.pt", "context.pt", "gen.pt", "ops2.pt", "links2.pt")
FIELDS = (
    "route",
    "program",
    "generated",
    "questions",
    "warnings",
    "error",
    "request",
    "bindings",
    "repairs",
    "route_errors",
    "alternative",
    "operation_prompt",
    "raw_program",
    "program_order",
    "program_inputs",
    "rank",
    "rejected",
)
read = gen_eval.read
digest = gen_eval.digest


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def links():
    phrases = json.loads((OUT / "link-phrases.json").read_text())
    for i, c in enumerate(context_links.cases()):
        for j in range(2):
            d = phrases["diameter"][(i // 2 + 3 * j) % 8]
            h = phrases["recess"][(3 * (i // 2) + j) % 8]
            yield dict(
                id=f"links-{i:02d}-{j}",
                group="independent",
                layout=c["id"],
                target=c["target"],
                prompt=c["prompt"].split(" Link ")[0] + " " + d + ". " + h + ".",
            )


def trials():
    for group, r in history.trials():
        yield history.metadata(group, r) | dict(suite="historical", source=r)
    for r in gen_eval.language_cases():
        yield r | dict(suite="language")
    for r in gen_eval.negatives():
        yield r | dict(suite="negative", states=0, target=None)
    for r in gen_affine.cases():
        yield r | dict(suite="affine", states=1 + len(r["target"]["edits"]))
    for r in bench2_cases.operations():
        yield dict(
            suite="operations",
            source=r,
            group=r["group"],
            layout=r["layout"],
            target=r["request"],
            id=r["id"],
            prompt=r["prompt"],
            states=1 + len(r["request"]["edits"]),
        )
    for r in links():
        yield r | dict(suite="links", states=1 + len(r["target"]["edits"]))


def key(r):
    return r["suite"], r["group"], r["id"]


def metadata(r):
    return {k: v for k, v in r.items() if k != "source"}


def predict(model, prompt):
    try:
        a = model.inspect(prompt)
    except ValueError as exc:
        return dict(error=str(exc))
    require("request" in a and "bindings" in a, "Missing proposal fields")
    return {k: a[k] for k in FIELDS if k in a}


def decisions(obj):
    # Tiny logit differences can occur on other CPU kernels.
    if isinstance(obj, (list, tuple)):
        return [decisions(v) for v in obj]
    if isinstance(obj, dict):
        return {
            k: decisions(v)
            for k, v in obj.items()
            if k not in ("confidence", "probability", "score")
        }
    return obj


def previous(rows):
    root = ROOT / "results/context"
    summary = json.loads((root / "summary.json").read_text())
    records = root / "scores.jsonl"
    old = [r for r in rows if r["suite"] == "historical"]
    require(
        digest(records) == summary["scores_sha256"]
        and fingerprint([(r["group"], r["source"]) for r in old]) == summary["trials_sha256"],
        "Changed historical inputs",
    )
    saved = {}
    for r, b in zip(old, read(records), strict=True):
        require(
            all(b[k] == v for k, v in metadata(r).items() if k not in ("suite", "predictions")),
            "Historical target mismatch",
        )
        saved[key(r)] = {
            frame_eval.signature(a): b["scores"][m]
            for m, a in b["predictions"].items()
            if "request" in a
        }
    return saved


def historical(row, cache):
    missing = {}
    answers = {}
    reused = []
    for name, a in row["predictions"].items():
        if "request" not in a:
            answers[name] = dict(nominal=False, all_states=False, error=a["error"])
        elif frame_eval.signature(a) in cache:
            answers[name] = cache[frame_eval.signature(a)]
            reused.append(name)
        else:
            missing[name] = a
    if missing:
        answers.update(frame_eval.evaluate((row["group"], row["source"], missing))["scores"])
    return metadata(row) | dict(scores=answers, reused=reused)


def reference(r):
    target = r["target"]
    if r["suite"] == "affine":
        refs = []
        graph = geometry.compile_graph(target)
        for edit in [{}, *target["edits"]]:
            shape = gen_affine.reference(r, edit)
            require(
                geometry.compare_shapes(shape, geometry.build(graph, edit or None)[0])["ok"],
                "Incorrect formula target",
            )
            refs.append(shape)
        return refs
    return geometry.references(dict(id=r["id"], request=target))


def group_score(batch):
    target = batch[0]["target"]
    refs = reference(batch[0])
    cache = {}
    scored = []
    for r in batch:
        require(r["target"] == target, "Inconsistent shared layout")
        scores = {}
        for name, a in r["predictions"].items():
            if "request" not in a:
                s = dict(nominal=False, all_states=False, error=a["error"])
            elif r["suite"] == "operations":
                # Edits follow the ordered source measurement mentions, including
                # when the stock is mentioned last or a parser swaps two roles.
                k = (r["id"], frame_eval.signature(a))
                if k not in cache:
                    cache[k] = geometry.assess(
                        (r["source"] | dict(split="operations"), a), refs=refs, include_raw=False
                    )["final"]
                s = cache[k]
            else:
                k = fingerprint(a["request"])
                if k not in cache:
                    if a["request"] == target | dict(edits=[]):
                        cache[k] = dict(
                            nominal=True, all_states=True, exact=True, states=["pass"] * len(refs)
                        )
                    else:
                        cache[k] = gen_eval.check_language(a["request"], target, refs)
                s = cache[k]
            scores[name] = s
        scored.append(metadata(r) | dict(scores=scores, reused=[]))
    return scored


def negative(r):
    return metadata(r) | dict(
        reused=[],
        scores={
            name: dict(nominal=False, all_states="request" not in a)
            for name, a in r["predictions"].items()
        },
    )


def stats(rows):
    result = dict(n=len(rows), states=sum(r["states"] for r in rows))
    for m in rows[0]["predictions"]:
        routes = Counter()
        successes = Counter()
        count = Counter(
            {
                k: 0
                for k in (
                    "pass",
                    "nominal",
                    "exact",
                    "rejected",
                    "questions",
                    "wrong_without_question",
                    "gains",
                    "losses",
                    "reused",
                    "edit_misses",
                    "disagreements",
                )
            }
        )
        for r in rows:
            a = r["predictions"][m]
            s = r["scores"][m]
            ok = s["all_states"]
            before = r["scores"]["gen1"]["all_states"]
            rejected = "request" not in a
            route = "rejected" if rejected else a.get("route", "unspecified")
            routes[route] += 1
            successes[route] += ok
            count["pass"] += ok
            count["nominal"] += s["nominal"]
            count["exact"] += bool(s.get("exact"))
            count["rejected"] += rejected
            count["questions"] += bool(a.get("questions"))
            count["wrong_without_question"] += not ok and not rejected and not a.get("questions")
            count["gains"] += ok and not before
            count["losses"] += before and not ok
            count["reused"] += m in r["reused"]
            count["edit_misses"] += s["nominal"] and not ok
            count["disagreements"] += bool(a.get("alternative"))
        result[m] = dict(count, routes=dict(routes), route_passes=dict(successes))
    return result


def totals(rows):
    suites = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        suites[r["suite"]].append(r)
        groups[r["suite"]][r["group"]].append(r)
    result = {s: stats(v) for s, v in suites.items()}
    result["groups"] = {s: {g: stats(v) for g, v in gs.items()} for s, gs in groups.items()}
    result["language"] = result["groups"]["language"]
    pairs = defaultdict(list)
    for r in suites["operations"]:
        pairs[r["layout"]].append(r)
    require(all(len(v) == 2 for v in pairs.values()), "Incomplete operation pair")
    result["operation_pairs"] = dict(
        n=len(pairs),
        **{
            m: sum(all(r["scores"][m]["all_states"] for r in v) for v in pairs.values())
            for m in suites["operations"][0]["predictions"]
        },
    )
    return result


def score(rows, root, jobs, full, stamp):
    past = {} if full else previous(rows)
    done = {}
    resume = root / "partial.jsonl"
    if resume.exists():
        for entry in read(resume):
            require(entry["stamp"] == stamp, "Changed run inputs")
            r = entry["result"]
            done[key(r)] = r
    batches = defaultdict(list)
    with ProcessPoolExecutor(jobs, initializer=worker) as pool, resume.open("a") as log:
        futures = []

        def save(r):
            done[key(r)] = r
            print(json.dumps(dict(stamp=stamp, result=r), allow_nan=False), file=log, flush=True)

        for r in rows:
            if key(r) in done:
                continue
            if r["suite"] == "negative":
                save(negative(r))
            elif r["suite"] == "historical":
                cache = past.get(key(r), {})
                if any(
                    "request" in a and frame_eval.signature(a) not in cache
                    for a in r["predictions"].values()
                ):
                    futures.append(pool.submit(historical, r, cache))
                else:
                    save(historical(r, cache))
            else:
                batches[(r["suite"] in ("operations", "affine"), fingerprint(r["target"]))].append(
                    r
                )
        futures.extend(pool.submit(group_score, b) for b in batches.values())
        print(len(done), "resolved,", len(futures), "geometry jobs", flush=True)
        for i, f in enumerate(as_completed(futures), 1):
            out = f.result()
            for v in out if isinstance(out, list) else [out]:
                save(v)
            if i % 25 == 0:
                print(i, "geometry jobs complete", flush=True)
    return [done[key(r)] for r in rows]


@cache
def load(name):
    from . import gen, gen2

    torch.set_num_threads(1)
    if name == "gen1":
        return gen.load()
    if name == "unfused":
        return gen2.load(strict=True, prior_weight=0)
    return gen2.load(strict=name == "strict")


def infer(task):
    name, prompt = task
    return predict(load(name), prompt)


def main():

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--full",
        action="store_true",
        help="Rebuild historical geometry instead of reusing matching checked requests",
    )
    p.add_argument("--predict-jobs", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.output
    summary = root / "summary.json"
    records = root / "scores.jsonl"
    rows = list(trials())
    require(len({key(r) for r in rows}) == len(rows), "Duplicate case")
    manifest = dict(
        weights={f: digest(ROOT / "weights" / f) for f in FILES}, trials_sha256=fingerprint(rows)
    )
    if args.verify:
        report = json.loads(summary.read_text())
        require(
            all(report[k] == v for k, v in manifest.items())
            and digest(records) == report["scores_sha256"],
            "Changed inputs or evidence",
        )
        saved = read(records)
    else:
        root.mkdir(parents=True, exist_ok=True)
        require(not summary.exists() and not records.exists(), "Use a fresh destination")
    seconds = {}
    with ProcessPoolExecutor(args.predict_jobs) as pool:
        for m in (*MODELS, "unfused"):
            start = time.monotonic()
            subset = [
                (i, r) for i, r in enumerate(rows) if m != "unfused" or r["suite"] == "operations"
            ]
            tasks = [(m, r["prompt"]) for _, r in subset]
            for n, ((i, r), a) in enumerate(
                zip(subset, pool.map(infer, tasks, chunksize=8), strict=True), 1
            ):
                r.setdefault("predictions", {})[m] = a
                if args.verify:
                    require(
                        key(saved[i]) == key(r)
                        and decisions(a) == decisions(saved[i]["predictions"][m]),
                        f"Changed prediction {m} {key(r)}",
                    )
                if n % 200 == 0:
                    print(m, n, flush=True)
            seconds[m] = time.monotonic() - start
            print(m, len(subset), round(seconds[m], 2), "seconds", flush=True)
    if args.verify:
        require(
            len(rows) == len(saved)
            and all(
                all(s[k] == v for k, v in metadata(r).items() if k != "predictions")
                for r, s in zip(rows, saved, strict=True)
            ),
            "Changed case",
        )
        require(all(report[k] == v for k, v in totals(saved).items()), "Changed totals")
        print("Verified predictions, evidence hashes and totals")
        return
    out = score(rows, root, args.jobs, args.full, fingerprint([manifest, rows, args.full]))
    result = totals(out)
    records.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in out))
    summary.write_text(
        json.dumps(
            dict(**manifest, scores_sha256=digest(records), prediction_seconds=seconds, **result),
            indent=2,
        )
        + "\n"
    )
    (root / "partial.jsonl").unlink(missing_ok=True)
    for suite in ("historical", "operations", "links", "negative", "affine"):
        print(suite, result[suite]["n"], {m: result[suite][m]["pass"] for m in MODELS})


if __name__ == "__main__":
    main()
