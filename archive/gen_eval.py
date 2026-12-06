"""Replay earlier CAD trials and test unseen relationship language with edit checks."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import torch

from . import context, context_eval as old, context_language, context_links, context_transfer
from . import frame_eval as frame, unified_eval as geometry
from .hybrid_data import worker
from .hybrid_native import require

OUT = context.OUT.parent / "gen"
BLIND = OUT / "blind.json"
PREVIOUS = "eefd82305178618539161a679f6b1cea352ca95f89818e951cff09aada1e105f"
HISTORY = ("context", "symbolic", "gen")
LANGUAGE = (*HISTORY, "normalized")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def language_cases():
    """Keep transfer references unchanged. Cross new selectors and relationship sentences."""
    blind = json.loads(BLIND.read_text())
    independent = json.loads((context.OUT / "independent-phrases.json").read_text())
    for index, case in enumerate(context_links.cases()):
        name = case["id"].split("-")[0]
        token = "the " + name + " boss"
        prompt = case["prompt"]
        body = prompt.split(" Link ", 1)[0]

        def row(group, text, variant=0):
            return dict(
                group=group,
                id=f"{group}-{case['id']}-{variant}",
                layout=case["id"],
                prompt=text,
                target=case["target"],
                states=1 + len(case["target"]["edits"]),
            )

        for group, text in context_transfer.variants(case):
            yield row(group, text)
        for j, phrase in enumerate(independent[name]):
            yield row("independent", prompt.replace(token, phrase), j)
        for j, phrase in enumerate(blind["selectors"][name]):
            k = index // 2
            instructions = " ".join(
                (blind["diameter"][(k + 3 * j) % 8], blind["recess"][(3 * k + j) % 8])
            )
            linked = body + " " + instructions
            yield row("fresh_selector", prompt.replace(token, phrase), j)
            yield row("fresh_links", linked, j)
            yield row("fresh", linked.replace(token, phrase), j)


def negatives():
    template = next(context_links.cases())["prompt"]
    for label, source, replacement in json.loads(BLIND.read_text())["negative"]:
        require(template.count(source) == 1, "Changed negative probe")
        yield dict(id=label, group="negative", prompt=template.replace(source, replacement))


def exclusions():
    """Reproduce the opaque phrase blocklist without passing test labels to training."""
    import re

    phrases = set()
    for row in [*language_cases(), *negatives()]:
        text = row["prompt"]
        phrases.add(text.split("Blind pocket on ")[1].split(",")[0])
        phrases.update(text.rstrip(".").split(". ")[-2:])

    def encode(text):
        text = re.sub(r"^(?:the |a )", "", text.lower())
        return sha256(re.sub(r"[^a-z0-9]+", " ", text).strip().encode()).hexdigest()

    return "".join(h + "\n" for h in sorted(map(encode, phrases)))


def translations(translator, row):
    """Probe marked phrases directly, even if segmentation or an earlier prediction failed."""
    text = row["prompt"]
    selector = text.split("Blind pocket on ")[1].split(",")[0]
    diameter, recess = text.rstrip(".").split(". ")[-2:]
    targets = {
        "selector": (selector, dict(selector=row["layout"].split("-")[0])),
        "diameter": (
            diameter,
            dict(target=4, field="diameter", source=2, source_field="diameter", scale=1, offset=0),
        ),
        "recess": (
            recess,
            dict(
                target=4, field="recess", source="parent", source_field="height", scale=1, offset=0
            ),
        ),
    }
    scores = {}
    for key, (phrase, expected) in targets.items():
        try:
            pred = translator.translate(phrase, "selector" if key == "selector" else "link")
        except ValueError as exc:
            pred = dict(error=str(exc))
        fields = {k: pred.get(k) for k in expected}
        if "error" in pred:
            fields["error"] = pred["error"]
        scores[key] = dict(
            phrase=phrase, expected=expected, predicted=fields, correct=fields == expected
        )
    return scores


def predict(model, prompt, name):
    try:
        a = (
            context_language.inspect(model, prompt)
            if name == "normalized"
            else model.inspect(prompt)
        )
        return a
    except ValueError as exc:
        return dict(error=str(exc))


def cache(task, baseline):
    group, row, preds = task
    require(
        all(baseline[k] == v for k, v in old.metadata(group, row).items()),
        "Historical target changed",
    )
    previous = {}
    for k, a in baseline["predictions"].items():
        if "request" in a:
            previous[frame.signature(a)] = baseline["scores"][k]
    for name in HISTORY[:2]:
        require(
            frame.signature(preds[name]) == frame.signature(baseline["predictions"][name]),
            "Earlier proposal changed",
        )
    scores = {}
    for k, a in preds.items():
        if "request" not in a:
            scores[k] = dict(nominal=False, all_states=False, error=a["error"])
        elif frame.signature(a) in previous:
            scores[k] = previous[frame.signature(a)]
        else:
            return None
    return old.metadata(group, row) | dict(predictions=preds, scores=scores, reused=True)


def rebuilt(task):
    row = old.evaluate(task)
    del row["reused_frame"]
    row["reused"] = False
    return row


def check_language(request, target, refs):
    """Require exact links and test each edit separately, even for a numerically coincident solid."""
    result = dict(
        exact=request == (target | dict(edits=[])), nominal=False, all_states=False, states=[]
    )
    try:
        graph = geometry.compile_graph(request)
        for i, (shape, patch) in enumerate(zip(refs, [{}, *target["edits"]], strict=True)):
            match = geometry.compare_shapes(shape, geometry.build(graph, patch or None)[0])
            result["states"].append(match["status"])
            if i == 0:
                result["nominal"] = match["ok"]
        result["all_states"] = result["exact"] and all(v == "pass" for v in result["states"])
    except (ValueError, KeyError) as exc:
        result["error"] = str(exc)
    return result


def score_language(rows):
    target = rows[0]["target"]
    refs = geometry.references(dict(request=target, id=rows[0]["layout"]))
    seen = {}
    for row in rows:
        require(row["target"] == target, "Mixed language targets")
        row["scores"] = {}
        for k, a in row["predictions"].items():
            if "request" not in a:
                s = dict(exact=False, nominal=False, all_states=False, error=a["error"])
            else:
                key = json.dumps(a["request"], sort_keys=True)
                if key not in seen:
                    seen[key] = check_language(a["request"], target, refs)
                s = seen[key]
            row["scores"][k] = s
    return rows


def stats(rows, models=HISTORY):
    result = dict(n=len(rows), states=sum(r["states"] for r in rows))
    routes = defaultdict(lambda: dict(n=0, translated=0, **{"pass": 0}))
    for row in rows:
        proposal = row["predictions"]["gen"]
        route = routes[
            proposal.get("route", "rejected" if "request" not in proposal else "unspecified")
        ]
        route["n"] += 1
        route["translated"] += bool(proposal.get("generated"))
        route["pass"] += row["scores"]["gen"]["all_states"]
    result["routes"] = dict(routes)
    for k in models:
        scores = [r["scores"][k] for r in rows]
        predictions = [r["predictions"][k] for r in rows]
        result[k] = {
            "pass": sum(s["all_states"] for s in scores),
            "nominal": sum(s["nominal"] for s in scores),
            "rejected": sum("request" not in a for a in predictions),
            "questions": sum(bool(a.get("questions")) for a in predictions),
            "gains_vs_ranked": sum(
                r["scores"][k]["all_states"] and not r["scores"]["symbolic"]["all_states"]
                for r in rows
            ),
            "losses_vs_ranked": sum(
                not r["scores"][k]["all_states"] and r["scores"]["symbolic"]["all_states"]
                for r in rows
            ),
        }
        if models == LANGUAGE:
            result[k]["exact"] = sum(s["exact"] for s in scores)
    return result


def grouped(rows, models):
    return {
        k: stats([r for r in rows if r["group"] == k], models)
        for k in sorted({r["group"] for r in rows})
    }


def routing_control(rows, baselines):
    """Compare the integrated parser with simple routing over already measured outputs."""
    import re

    groups = defaultdict(lambda: dict(n=0, baseline=0, gen=0, gains=0, losses=0))
    for row, base in zip(rows, baselines, strict=True):
        require(
            (row["group"], row["id"], row["prompt"]) == (base["group"], base["id"], base["prompt"]),
            "Routing trial changed",
        )
        terms = set(re.findall("[a-z]+", row["prompt"].lower()))
        route = "symbolic" if terms.intersection(context.REL) else "cnn"
        a = base["scores"][route]["all_states"]
        b = row["scores"]["gen"]["all_states"]
        for key in (route, "overall"):
            group = groups[key]
            group["n"] += 1
            group["baseline"] += a
            group["gen"] += b
            group["gains"] += bool(b and not a)
            group["losses"] += bool(a and not b)
    return dict(groups)


def totals(rows, language, negative):
    fresh = [r["translation"] for r in language if r["group"] == "fresh"]
    return dict(
        routing_control=routing_control(rows, read(context.OUT / "scores.jsonl")),
        translation=dict(
            n=len(fresh),
            joint=sum(all(s["correct"] for s in r.values()) for r in fresh),
            **{k: sum(r[k]["correct"] for r in fresh) for k in ("selector", "diameter", "recess")},
        ),
        overall=stats(rows),
        historical=stats([r for r in rows if not r["pair"] and r["group"] != "axis_probe"]),
        axis_probe=stats([r for r in rows if r["group"] == "axis_probe"]),
        contextual=stats([r for r in rows if r["pair"]]),
        groups=grouped(rows, HISTORY),
        reused=sum(r["reused"] for r in rows),
        language=grouped(language, LANGUAGE),
        negative=dict(
            n=len(negative),
            rejected={
                k: sum("request" not in r["predictions"][k] for r in negative) for k in LANGUAGE
            },
        ),
    )


def decision(a):
    # Generated token IDs and operations matter, while tiny probability changes do not.
    generated = [
        {k: v for k, v in item.items() if k != "confidence"} for item in a.get("generated", [])
    ]
    return old.decision(a), a.get("route"), generated, a.get("warnings")


def verify_predictions(new, saved):
    for a, b in zip(new, saved, strict=True):
        require(all(a[k] == b[k] for k in a if k != "predictions"), "Changed input " + a["id"])
        for k, p in a["predictions"].items():
            require(
                decision(p) == decision(b["predictions"][k]),
                "Changed prediction " + k + " " + a["id"],
            )


def main():
    from . import gen

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--current",
        action="store_true",
        help="Evaluate revised segmentation instead of the frozen comparison",
    )
    parser.add_argument("--full", action="store_true", help="Rebuild all historical geometry")
    parser.add_argument(
        "--verify", action="store_true", help="Replay decisions and verify saved counts and hashes"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.output
    files = [root / (n + ".jsonl") for n in ("scores", "language", "negative")]
    summary = root / "summary.json"
    previous = context.OUT / "scores.jsonl"
    old_summary = json.loads((context.OUT / "summary.json").read_text())
    history = list(old.trials())
    require(
        digest(previous) == PREVIOUS == old_summary["scores_sha256"]
        and sha256(json.dumps(history, sort_keys=True).encode()).hexdigest()
        == old_summary["trials_sha256"],
        "Changed historical inputs",
    )
    require(exclusions() == (OUT / "exclude.txt").read_text(), "Changed language exclusions")
    manifest = dict(
        previous_sha256=PREVIOUS,
        blind_sha256=digest(BLIND),
        weights={
            p.name: digest(p)
            for p in (context.WEIGHTS, context.frame.CONTROL, context.WEIGHTS.with_name("gen.pt"))
        },
    )
    if args.verify:
        report = json.loads(summary.read_text())
        require(
            report.get("variant", "frozen") == ("current" if args.current else "frozen"),
            "Wrong segmentation variant",
        )
        require(
            all(report[k] == v for k, v in manifest.items())
            and report["sha256"] == {p.name: digest(p) for p in files},
            "Changed benchmark evidence",
        )
    else:
        root.mkdir(parents=True, exist_ok=True)
        require(not any(p.exists() for p in [summary, *files]), "Choose a fresh output directory")
    models = dict(
        context=context.load(),
        symbolic=context.load(symbolic=True),
        gen=gen.load(frozen=not args.current),
    )
    models["normalized"] = models["context"]
    language = list(language_cases())
    negative = list(negatives())
    historical = [old.metadata(g, r) for g, r in history]
    for k, model in models.items():
        for r in ([] if k == "normalized" else historical) + language + negative:
            r.setdefault("predictions", {})[k] = predict(model, r["prompt"], k)
        print("Predicted", k, flush=True)
    for row in language:
        if row["group"] == "fresh":
            row["translation"] = translations(models["gen"].translator, row)
    if args.verify:
        saved = list(map(read, files))
        for a, b in zip((historical, language, negative), saved, strict=True):
            verify_predictions(a, b)
        require(all(report[k] == v for k, v in totals(*saved).items()), "Changed totals")
        print("Verified predictions, evidence hashes and totals")
        return
    done = {}
    pending = []
    for (g, r), item, baseline in zip(history, historical, read(previous), strict=True):
        task = g, r, item["predictions"]
        cached = cache(task, baseline)
        if cached is None or args.full:
            pending.append(task)
        else:
            done[g, r["id"]] = cached
    batches = defaultdict(list)
    for row in language:
        batches[row["layout"]].append(row)
    print(
        "Rebuilding",
        len(pending),
        "historical designs and",
        len(batches),
        "language layouts",
        flush=True,
    )
    with ProcessPoolExecutor(args.jobs, initializer=worker) as pool:
        checked = {
            r["id"]: r for batch in pool.map(score_language, batches.values()) for r in batch
        }
        for row in pool.map(rebuilt, pending):
            done[row["group"], row["id"]] = row
    rows = [done[g, r["id"]] for g, r in history]
    language = [checked[r["id"]] for r in language]
    for r, b in zip(rows, read(previous), strict=True):
        for k in HISTORY[:2]:
            for field in ("nominal", "all_states"):
                require(
                    r["scores"][k][field] == b["scores"][k][field], "Historical outcome changed"
                )
    for p, batch in zip(files, (rows, language, negative), strict=True):
        p.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in batch))
    report = (
        manifest
        | totals(rows, language, negative)
        | dict(
            variant="current" if args.current else "frozen",
            sha256={p.name: digest(p) for p in files},
        )
    )
    summary.write_text(json.dumps(report, indent=2) + "\n")
    print("Historical", report["overall"])
    for k, g in report["language"].items():
        print(k, g["n"], {m: g[m]["pass"] for m in LANGUAGE})
    print(report["negative"])


if __name__ == "__main__":
    main()
