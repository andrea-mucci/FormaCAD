"""Evaluate four wordings per new layout and an invalid dependency control."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from .blind3_cases import cases, expected
from .design import build, compare_shapes
from .hybrid_native import require
from .unified_geometry import SIZES, compile_graph, oracle

ROOT = Path(__file__).resolve().parents[1]
FROZEN = "dda91557972c6b00f2e802311d7bd04965157e8eb3a5a6303aa0ef4407e925fd"
MODELS = ("gen2", "strict", "hybrid")


def fingerprint(x):
    return sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def inputs():
    rows = list(cases())
    require(fingerprint(rows) == FROZEN, "Frozen comparison inputs changed")
    return rows


def states(target):
    return [{}, *target["edits"]]


def names(target):
    # All operation descriptions preserve measurement order, even when joined.
    return ["width", "depth", "thickness"] + [
        f[k] for f in target["features"] for k in ("x", "y", *SIZES[f["kind"]])
    ]


def references(index, target):
    graph = compile_graph(target)
    solids = []
    evidence = []
    for edit in states(target):
        p = target["parameters"] | edit
        p.update(expected(index, p))
        ref = oracle(dict(parameters=p, features=target["features"]), {})
        match = compare_shapes(ref, build(graph, edit or None)[0])
        require(match["ok"], "Independent dimensions or geometry disagree")
        if solids:
            require(
                compare_shapes(solids[0], ref)["status"] == "fail", "Edit must change the solid"
            )
        solids.append(ref)
        evidence.append(
            dict(
                edit=edit, volume_mm3=ref.Volume(), relative_difference=match["relative_difference"]
            )
        )
    return solids, evidence


def canonical(request):
    r = deepcopy(request)
    r["edits"] = []
    for link in r.get("relations", {}).values():
        if "terms" in link:
            link["terms"].sort(key=lambda t: t["source"])
    return r


def assess(target, refs, prediction):
    if "request" not in prediction or target is None:
        return dict(nominal=False, all_states=target is None and "request" not in prediction)
    r = prediction["request"]
    exact = canonical(r) == canonical(target)
    bindings = [v["parameter"] for v in prediction["bindings"]]
    required = names(target)
    results = []
    graph = compile_graph(r)
    for e, ref in zip(states(target), refs, strict=True):
        if e and len(bindings) != len(required):
            results.append(dict(ok=False, error="Missing or extra measurement bindings"))
            continue
        patch = {bindings[required.index(k)]: v for k, v in e.items()}
        try:
            match = compare_shapes(ref, build(graph, patch or None)[0])
            results.append(dict(ok=match["ok"], relative_difference=match["relative_difference"]))
        except ValueError as exc:
            results.append(dict(ok=False, error=str(exc)))
    aligned = bindings == required
    return dict(
        nominal=results[0]["ok"],
        exact=exact,
        bindings=aligned,
        states=results,
        all_states=exact and aligned and all(v["ok"] for v in results),
    )


def summarize(rows):
    summary = {}
    for group in dict.fromkeys(r["group"] for r in rows):
        subset = [r for r in rows if r["group"] == group]
        summary[group] = {}
        for m in MODELS:
            passed = sum(r["scores"][m]["all_states"] for r in subset)
            rejected = sum("request" not in r["predictions"][m] for r in subset)
            summary[group][m] = {
                "n": len(subset),
                "pass": passed,
                "nominal": sum(r["scores"][m]["nominal"] for r in subset),
                "rejected": rejected,
                "wrong": sum(
                    "request" in r["predictions"][m] and not r["scores"][m]["all_states"]
                    for r in subset
                ),
            }
    return summary


def predict(model, text):
    try:
        return model.inspect(text)
    except ValueError as exc:
        return dict(error=str(exc))


def evaluate(models=None):
    rows = inputs()
    # Predict first, passing only the text. The reference construction never
    # participates in selecting an interpretation.
    if models is not None:
        for r in rows:
            r["predictions"] = {m: predict(model, r["prompt"]) for m, model in models.items()}
    proof = {}
    cache = {}
    refs_by_layout = {}
    for r in rows:
        i = r["layout"]
        target = r["target"]
        if i not in proof:
            refs_by_layout[i], proof[i] = references(i, target)
        if models is None:
            continue
        r["scores"] = {}
        for m, a in r["predictions"].items():
            key = (i, target is None, fingerprint([a.get("request"), a.get("bindings")]))
            if key not in cache:
                cache[key] = assess(target, refs_by_layout[i], a)
            r["scores"][m] = cache[key]
    out = dict(inputs_sha256=FROZEN, references=proof)
    if models is not None:
        out.update(summary=summarize(rows), rows=rows)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--references-only", action="store_true")
    args = parser.parse_args()
    models = None
    if not args.references_only:
        import torch
        from . import gen2, gen3

        torch.set_num_threads(1)
        models = dict(gen2=gen2.load(), strict=gen3.load(strict=True), hybrid=gen3.load())
    report = evaluate(models)
    if models:
        report["weights"] = {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "weights").glob("*.pt"))
            if p.name
            in {
                "segment3.pt",
                "formula3.pt",
                "frame-cnn.pt",
                "ops2.pt",
                "links2.pt",
                "links3.pt",
                "gen.pt",
                "context.pt",
            }
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        report.get(
            "summary", f"{sum(map(len, report['references'].values()))} reference states checked"
        )
    )


if __name__ == "__main__":
    main()
