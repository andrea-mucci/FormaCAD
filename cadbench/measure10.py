"""Run the smaller checkpoint alone on the new paired probes and measure training overlap."""

import json

from . import (
    gen10,
    human7_intake as keys,
    measure10_cases,
    model9,
    model9_train,
    wording8,
    wording9,
)


def structure(q):
    return keys.graph_key(q | dict(parameters=sorted(q["parameters"])))


def run():
    tasks = list(measure10_cases.inputs())
    train = list(model9_train.public_rows())
    layouts = [r["request"] for r in tasks if r["suite"] == "measure_metric"]
    texts = {keys.wording(r["text"]) for r in train}
    graphs = {keys.graph_key(r["request"]) for r in train}
    structures = {structure(r["request"]) for r in train}
    orders = {keys.order(r["request"]) for r in train}
    overlap = dict(
        training=len(train),
        prompts=len(tasks),
        layouts=len(layouts),
        shared_prompts=sum(keys.wording(r["text"]) in texts for r in tasks),
        shared_graphs=sum(keys.graph_key(q) in graphs for q in layouts),
        familiar_structures=sum(structure(q) in structures for q in layouts),
        familiar_orders=sum(keys.order(q) in orders for q in layouts),
    )
    parser = gen10.load(strict=True, dimension_weights=model9.WEIGHTS)
    rows = []
    for case in tasks:
        q = case["request"]
        edit = wording8.edits(q) if q else None
        refs = [wording8.oracle(q, e) for e in ({}, edit)] if q else None
        rows.append(
            case | dict(edit=edit, small=wording8.score(parser, case["text"], q, edit, refs))
        )
    return dict(
        overlap=overlap,
        weights_sha256=wording9.base.b.digest(model9.WEIGHTS),
        totals=wording9.summary(rows, ("small",)),
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
