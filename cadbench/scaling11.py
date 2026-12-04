"""Paired architecture and decoding comparison on longer synthetic CAD requests."""

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from random import Random

import torch

from . import (
    human7_intake as keys,
    model9,
    model11 as model,
    model11_audit as audit,
    model11_data as data,
    wording8,
)
from .hybrid_native import require

SIZES = {"small": model.SMALL, "large": model.WEIGHTS}


def holdout(train, vocab):
    """Balance familiar and unseen operation orders at each supported length."""

    def encoded(text):
        return tuple(vocab.get(t.word, 1) for t in data.scan(text))

    seen = {encoded(row["text"]) for row in train}
    graphs = {keys.graph_key(row["request"]) for row in train}
    orders = {keys.order(row["request"]) for row in train}
    rng = Random(1103)
    for n in range(4, 7):
        for familiar in (True, False):
            candidates = [
                ops for ops in product(model9.OPS[1:], repeat=n) if (ops in orders) == familiar
            ]
            require(candidates, "Missing length/order stratum")
            rng.shuffle(candidates)
            for i in range(24):
                ops = candidates[i % len(candidates)]
                for _ in range(100):
                    row = data.render(rng, ops)
                    code = encoded(row["text"])
                    graph = keys.graph_key(row["request"])
                    if code not in seen and graph not in graphs:
                        break
                else:
                    raise ValueError("Could not generate a distinct request")
                seen.add(code)
                graphs.add(graph)
                audit.check_labels(row)
                yield row | dict(length=n, familiar=familiar, geometry_probe=i < 2)


def evaluate(row, path, constrained):
    try:
        prediction = model.predict(row["text"], path, constrained=constrained)
    except ValueError:
        return "refused"
    require(model.replay(prediction) == prediction["request"], "Trace failed replay")
    return "exact" if prediction["request"] == row["request"] else "wrong"


def geometry(row):
    """Audit the target graph once. Only exact predictions can inherit this check."""
    target = row["request"]
    graph = wording8.compile_graph(target)
    edit = wording8.edits(target)
    for e in ({}, edit):
        actual = wording8.build(graph, e or None)[0]
        require(
            wording8.compare_shapes(actual, wording8.oracle(target, e))["ok"], "Geometry mismatch"
        )
    return edit


def summarize(rows):
    def group(subset):
        by_mode = {k: dict(Counter(r["scores"][k] for r in subset)) for k in rows[0]["scores"]}
        transitions = Counter(r["scores"]["small"] + "_to_" + r["scores"]["large"] for r in subset)
        return dict(
            n=len(subset),
            unique_orders=len({keys.order(r["request"]) for r in subset}),
            scores=by_mode,
            small_to_large=dict(transitions),
        )

    return dict(
        all=group(rows),
        geometry=group([r for r in rows if r["geometry_probe"]]),
        by_length={str(i): group([r for r in rows if r["length"] == i]) for i in range(4, 7)},
        familiar=group([r for r in rows if r["familiar"]]),
        unseen=group([r for r in rows if not r["familiar"]]),
    )


def run():
    torch.set_num_threads(1)
    checkpoints = {}
    _, vocab = model.load(model.SMALL)
    for name, path in SIZES.items():
        net, words = model.load(path)
        require(vocab == words, "Different vocabularies")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        checkpoints[name] = dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            parameters=sum(p.numel() for p in net.parameters()),
            architecture=obj["architecture"],
            loss=obj["loss"],
            synthetic=obj["synthetic"],
        )
    train = list(data.public_rows())
    tasks = list(holdout(train, vocab))
    rows = []
    for task in tasks:
        scores = {}
        for name, path in SIZES.items():
            scores[name] = evaluate(task, path, True)
            scores[name + "_raw"] = evaluate(task, path, False)
        rows.append(
            dict(
                text=task["text"],
                request=task["request"],
                length=task["length"],
                familiar=task["familiar"],
                geometry_probe=task["geometry_probe"],
                edit=geometry(task) if task["geometry_probe"] else None,
                scores=scores,
            )
        )
    return dict(
        training_sha256=audit.digest(train),
        inputs_sha256=audit.digest(tasks),
        checkpoints=checkpoints,
        criterion="Exact named editable graph before geometry. The marked subset also checks the target solid before and after editing.",
        totals=summarize(rows),
        rows=rows,
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
