"""Compare two neural scales and explicit parsing, including live-driver edits in OCCT."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import torch

from . import whole7 as w, whole7_data as data
from .design import build, compare_shapes
from .hybrid_data import worker
from .unified_geometry import compile_graph, oracle


def geometry(request):
    p = request["parameters"]
    # Perturb every independent feature driver so shared, negated and chained links move.
    edit = {
        k: v + (0.5 if k.endswith(("_x", "_y")) else -0.25)
        for k, v in p.items()
        if k.startswith("f")
    }
    graph = compile_graph(request | dict(edits=[edit]))

    def matches(e):
        return bool(compare_shapes(build(graph, e or None)[0], oracle(request, e))["ok"])

    return dict(edit=edit, nominal=matches({}), edited=matches(edit))


def score(words, values, target, expected, path):
    result = dict(
        operations=False,
        owners=False,
        fields=False,
        links=False,
        raw=False,
        accepted=False,
        exact=False,
    )
    try:
        pred = w.generate(words, values, path) if path else w.alignment(words, values)
        result["operations"] = pred["operations"] == target["operations"]
        for field in ("owner", "field", "link"):
            result[field + "s"] = [a[field] for a in pred["arguments"]] == [
                a[field] for a in target["arguments"]
            ]
        result["raw"] = all(pred[k] == v for k, v in target.items())
        if path:
            result["minimum_score"] = pred["minimum_score"]
        if not result["raw"]:
            result["prediction"] = pred
        proposal = w.checked(words, values, pred) if path else w.lower(pred)
        result["accepted"] = True
        result["exact"] = proposal["request"] == expected == w.replay(proposal)
    except ValueError as exc:
        result["error"] = str(exc)
    return result


def evaluate(jobs, small=w.SMALL, large=w.WEIGHTS):
    torch.set_num_threads(1)
    paths = dict(rules=None, small=small, large=large)
    models = {}
    for key, path in paths.items():
        if path:
            ckpt = torch.load(path, weights_only=True, map_location="cpu")
            models[key] = dict(
                parameters=sum(p.numel() for p in w.load(path)[0].parameters()),
                sha256=sha256(path.read_bytes()).hexdigest(),
                **{k: ckpt[k] for k in ("synthetic", "extra", "loss")},
            )
    seen = set()
    orders = set()
    for r in data.training():
        seen.add(tuple(w.tokens(r["text"])[0]))
        orders.add(tuple(f["kind"] for f in r["request"]["features"]))
    rows = list(data.evaluation())
    for r in rows:
        order = tuple(f["kind"] for f in r["request"]["features"])
        assert (order not in orders) == (r["suite"] == "orders")
        words, values = w.tokens(r["text"])
        target = data.supervise(r["text"], r["request"])["trace"]
        r["seen_tokens"] = tuple(words) in seen
        r["models"] = {
            k: score(words, values, target, r["request"], path) for k, path in paths.items()
        }
    # All exact matches are the very same graph, with the same edit. Build once per case.
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        for r, g in zip(rows, pool.map(geometry, [r["request"] for r in rows]), strict=True):
            r["geometry"] = g
    totals = {}
    for suite in ("orders", "wording"):
        subset = [r for r in rows if r["suite"] == suite]
        totals[suite] = dict(
            n=len(subset),
            linked=sum(bool(r["request"].get("relations")) for r in subset),
            seen_tokens=sum(r["seen_tokens"] for r in subset),
        )
        for key in paths:
            keys = ("operations", "owners", "fields", "links", "raw", "accepted", "exact")
            counts = {k: sum(r["models"][key][k] for r in subset) for k in keys}
            for k in ("nominal", "edited"):
                counts[k] = sum(r["models"][key]["exact"] and r["geometry"][k] for r in subset)
            counts["linked_exact"] = sum(
                bool(r["request"].get("relations")) and r["models"][key]["exact"] for r in subset
            )
            totals[suite][key] = counts
    return dict(models=models, totals=totals, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--small", type=Path, default=w.SMALL)
    p.add_argument("--large", type=Path, default=w.WEIGHTS)
    args = p.parse_args()
    report = evaluate(args.jobs, args.small, args.large)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["totals"], indent=2))
