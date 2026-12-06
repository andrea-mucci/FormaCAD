"""Score unseen sentence frames, nominal solids and joint edits without grammar fallback."""

import argparse
import hashlib
import json
from pathlib import Path
import torch
from . import ops5 as o, ops5_data as data, features4, finish4
from .design import build, compare_shapes
from .unified_geometry import compile_graph, oracle

BASE = "Plate 180 x 150 x 10 mm."


def reference(row):
    _, values = o.tokens(row["text"])
    fields = {label: values[i] for i, label in row["labels"].items()}
    return o.lower(row["operation"], row["edge"], fields, row["text"])


def request(spec):
    a = features4.apply(features4.stock(BASE), {k: spec[k] for k in ("rectangle", "pattern")})
    return finish4.apply(a, spec["finish"])["request"]


def run(path=o.WEIGHTS, initial=False):
    torch.set_num_threads(2)
    train = {tuple(row["words"]) for row in data.training(initial=initial)}
    rows = []
    for group in data.evaluation():
        gold = {}
        predicted = {}
        scores = []
        for row in group:
            assert tuple(row["words"]) not in train
            text = row["text"]
            k, p = reference(row)
            gold[k] = p
            score = dict(text=text, expected=p, kind=k)
            try:
                score["gen4"] = o.legacy(text) == (k, p)
            except ValueError:
                score["gen4"] = False
            try:
                kind, spec, record = o.decode(text, path)
                predicted[kind] = spec
                score.update(exact=(kind, spec) == (k, p), trace=record)
            except ValueError as exc:
                score.update(exact=False, error=str(exc))
            scores.append(score)
        prompt = BASE + " " + " ".join(s["text"] + "." for s in scores)
        expected = request(gold)
        result = dict(prompt=prompt, operations=scores, exact=False, nominal=False, edited=False)
        rows.append(result)
        if predicted != gold:
            continue
        body, spec, finish, trace = o.split(prompt, path)
        assert body == BASE and all(t["source"] == "neural" for t in trace)
        actual = request(dict(**spec, finish=finish))
        result["exact"] = actual == expected
        edit = {"f1_length": 19, "finish_size": 2.25}
        edit.update({"pitch_" + a: 0.95 * v for a, v in gold["pattern"]["pitch"].items()})
        result["edit"] = edit
        graph = compile_graph(actual | dict(edits=[edit]))
        for name, change in [("nominal", {}), ("edited", edit)]:
            result[name] = bool(
                compare_shapes(build(graph, change or None)[0], oracle(expected, change))["ok"]
            )
    ops = [op for r in rows for op in r["operations"]]
    totals = dict(
        designs=len(rows),
        sentences=len(ops),
        gen4_sentences=sum(op["gen4"] for op in ops),
        neural_sentences=sum(op["exact"] for op in ops),
        **{k: sum(r[k] for r in rows) for k in ("exact", "nominal", "edited")},
    )
    model, _ = o.load(path)
    return dict(
        weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),
        training_sentences=sum(1 for _ in data.training()),
        totals=totals,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=o.WEIGHTS)
    p.add_argument("--initial", action="store_true")
    args = p.parse_args()
    report = run(args.weights, args.initial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["totals"])
