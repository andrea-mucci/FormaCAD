"""Pair familiar wording and an independently written template family on unseen graphs."""

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from random import Random

import torch

from . import (
    human7_intake as keys,
    model9 as m,
    model11,
    model11_audit,
    model12 as model,
    model12_audit as audit,
    model12_data as data,
    scaling11,
)
from .hybrid_native import require

SIZES = {"small": model.SMALL, "large": model.WEIGHTS}


def rewrite(r, request):
    """Evaluation-only renderer. Keep the named graph and change the language."""
    p = request["parameters"]
    dims = [f"[{k}:{p[k]}]" for k in ("width", "depth", "thickness")]
    parts = [
        f"Please use a [plate:plate] {dims[0]} wide by {dims[1]} deep and {dims[2]} thick in mm"
    ]
    layout = []
    for i, feature in enumerate(request["features"], 1):
        op = feature["kind"]
        noun = f"[f{i}:{m.NOUN[m.OPS.index(op)]}]"
        phrases = []
        values = []
        for field in m.w.FIELDS[op]:
            key = feature[field]
            label = "depth" if field == "recess" else field
            if key in p:
                n = p[key]
                values.append(n)
                v = f"[{key}:{n}]"
                phrases.append(
                    r.choice(
                        [
                            f"its {label} should be {v}",
                            f"give it {label} {v}",
                            f"{label} set to {v}",
                        ]
                    )
                )
            else:
                rel = request["relations"][key]
                j = int(rel["source"][1])
                neg = rel["scale"] == -1
                values.append(("-" if neg else "") + rel["source"])
                verb = (
                    r.choice(["opposite to", "negative of"])
                    if neg
                    else r.choice(["linked to", "same as"])
                )
                source = r.choice([f"feature {j}", f"the {data.ORDINAL[j]}"])
                phrases.append(f"keep its {label} [{key}:{verb} {source}]")
        r.shuffle(phrases)
        parts.append(
            r.choice(["For the next ", "As for this ", "For a "])
            + noun
            + ", "
            + ", then ".join(phrases)
        )
        layout.append((op, *values))
    return data.old.annotated(
        ". ".join(parts) + ".", layout, p["width"], p["depth"], p["thickness"], data.MAX
    )


def holdout(train, vocab):
    """Twelve pairs per length and operation-order familiarity stratum."""

    def encoded(text):
        return tuple(vocab.get(t.word, 1) for t in data.scan(text))

    seen = {encoded(row["text"]) for row in train}
    graphs = {keys.graph_key(row["request"]) for row in train}
    orders = {keys.order(row["request"]) for row in train}
    rng = Random(1203)
    for n in range(4, data.MAX + 1):
        for familiar in (True, False):
            candidates = [
                ops for ops in product(m.OPS[1:], repeat=n) if (ops in orders) == familiar
            ]
            require(candidates, "Missing operation-order stratum")
            rng.shuffle(candidates)
            for i in range(12):
                ops = candidates[i % len(candidates)]
                style = "deferred" if i % 2 == 0 else "varied"
                for _ in range(100):
                    row = data.render(rng, ops, style=style)
                    alt = rewrite(rng, row["request"])
                    require(row["request"] == alt["request"], "Rewrite changed the target")
                    codes = {encoded(row["text"]), encoded(alt["text"])}
                    graph = keys.graph_key(row["request"])
                    if len(codes) == 2 and not seen.intersection(codes) and graph not in graphs:
                        break
                else:
                    raise ValueError("Could not generate a distinct graph and reader inputs")
                seen.update(codes)
                graphs.add(graph)
                for name, item in ((style, row), ("rewrite", alt)):
                    audit.check_labels(item)
                    yield item | dict(length=n, familiar=familiar, geometry_probe=True, style=name)


def evaluate(row, reader, path, constrained):
    try:
        prediction = reader.predict(row["text"], path, constrained=constrained)
    except ValueError:
        return "refused"
    require(reader.replay(prediction) == prediction["request"], "Trace failed replay")
    return "exact" if prediction["request"] == row["request"] else "wrong"


def summarize(rows):
    def group(subset):
        return dict(
            n=len(subset),
            layouts=len({keys.graph_key(r["request"]) for r in subset}),
            scores={k: dict(Counter(r["scores"][k] for r in subset)) for k in rows[0]["scores"]},
            small_to_large=dict(
                Counter(r["scores"]["small"] + "_to_" + r["scores"]["large"] for r in subset)
            ),
        )

    return dict(
        all=group(rows),
        geometry=group([r for r in rows if r["geometry_probe"]]),
        by_length={
            str(i): group([r for r in rows if r["length"] == i]) for i in range(4, data.MAX + 1)
        },
        familiar=group([r for r in rows if r["familiar"]]),
        unseen=group([r for r in rows if not r["familiar"]]),
        training_styles=group([r for r in rows if r["style"] != "rewrite"]),
        rewrite=group([r for r in rows if r["style"] == "rewrite"]),
        shared_lengths=group([r for r in rows if r["length"] <= 6]),
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    torch.set_num_threads(1)
    checkpoints = {}
    _, vocab = model.load(model.SMALL)
    for name, path in SIZES.items():
        net, words = model.load(path)
        require(vocab == words, "Different vocabularies")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        checkpoints[name] = dict(
            sha256=digest(path),
            parameters=sum(p.numel() for p in net.parameters()),
            architecture=obj["architecture"],
            loss=obj["loss"],
            synthetic=obj["synthetic"],
        )
    train = list(data.public_rows())
    tasks = list(holdout(train, vocab))
    rows = []
    geometry = {}
    for task in tasks:
        scores = {"gen11": evaluate(task, model11, model11.WEIGHTS, True)}
        for name, path in SIZES.items():
            scores[name] = evaluate(task, model, path, True)
            scores[name + "_raw"] = evaluate(task, model, path, False)
        key = keys.graph_key(task["request"])
        if key not in geometry:
            geometry[key] = scaling11.geometry(task)
        rows.append(
            {k: v for k, v in task.items() if k != "spans"}
            | dict(edit=geometry[key], scores=scores)
        )
    return dict(
        training_sha256=model11_audit.digest(train),
        inputs_sha256=model11_audit.digest(tasks),
        checkpoints=checkpoints,
        gen11_large_sha256=digest(model11.WEIGHTS),
        criterion="Exact named graph. Each target's original and edited solids are verified. Only exact graphs inherit that check. Each layout appears twice. Gen-11 uses its larger reader alone and supports up to six features.",
        totals=summarize(rows),
        rows=rows,
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
