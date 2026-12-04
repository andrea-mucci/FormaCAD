"""Frozen-reader comparison on prior diagnostics and new paired wording challenges."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from random import Random

import torch

from . import (
    diverse12,
    human7_intake as keys,
    model9 as m,
    model11_audit,
    model12,
    model12_data as data,
    model13,
    model13_train,
    scaling11,
    scaling12,
)
from .hybrid_native import require

PREVIOUS = diverse12.PRIMARY.parent
READERS = {
    "large": (model12, model12.WEIGHTS, True),
    "diverse": (model12, diverse12.WEIGHTS, True),
    "gen13": (model13, model13.WEIGHTS, True),
    "unconstrained": (model13, model13.WEIGHTS, False),
}


def describe(q, r, *, reordered):
    """Evaluation only. Reorder stock dimensions and mix prefix/suffix wording in one arm."""
    p = q["parameters"]
    a, b, c = [f"[{k}:{p[k]}]" for k in ("width", "depth", "thickness")]
    if reordered:
        header = f"I have a [plate:plate] {c} mm thick, {a} mm wide and {b} mm deep"
        leads = ["I'd like a", "Now machine a", "That leaves a", "Allow room for a"]
    else:
        header = f"For this job use a [plate:plate] of width {a}, depth {b}, thickness {c} mm"
        leads = ["Please include this", "I would like the next", "Also put in a", "Add another"]
    parts = [header]
    layout = []
    for i, f in enumerate(q["features"], 1):
        op = f["kind"]
        noun = r.choice(data.NAMES[op])
        phrases = []
        values = []
        for field in m.w.FIELDS[op]:
            key = f[field]
            label = "depth" if field == "recess" else field
            if key in p:
                values.append(p[key])
                v = f"[{key}:{p[key]}]"
                if reordered and field in data.AFTER:
                    phrase = f"{v} mm {data.AFTER[field]}"
                else:
                    phrase = r.choice(
                        [
                            f"{label} to be {v}",
                            f"please make {label} {v}",
                            f"use {v} for {label}" if reordered else f"give it {label} of {v}",
                        ]
                    )
            else:
                rel = q["relations"][key]
                j = int(rel["source"][1])
                negative = rel["scale"] < 0
                values.append(("-" if negative else "") + rel["source"])
                verb = r.choice(
                    ["negative of", "opposite to"]
                    if negative
                    else ["equal to", "matching", "coupled to"]
                )
                ref = r.choice([f"the {data.ORDINAL[j]}", f"feature {j}"])
                phrase = f"have the {label} be [{key}:{verb} {ref}]"
            phrases.append(phrase)
        r.shuffle(phrases)
        layout.append((op, *values))
        parts.append(f"{r.choice(leads)} [f{i}:{noun}], " + ", ".join(phrases))
    row = data.old.annotated(
        ". ".join(parts) + ".", layout, p["width"], p["depth"], p["thickness"], data.MAX
    )
    require(row["request"] == q, "Wording changed graph")
    # Independent Gen-12 annotation replay verifies the original character spans.
    require(model12.validate_labels(row) == row["spans"], "Bad evaluation labels")
    return row


def control(row, i):
    text = row["text"]
    a, b = row["spans"]["width"]["value"]
    variants = [
        ("missing_width", text[:a] + text[b:]),
        ("duplicate_depth", text.replace("of width", "of depth", 1)),
        (
            "negated_feature",
            text[: row["spans"]["f1"][0]] + "omit " + text[row["spans"]["f1"][0] :],
        ),
        ("conflicting_units", text[:b] + " mm cm" + text[b:]),
    ]
    name, altered = variants[i % len(variants)]
    require(text != altered, "Unchanged control")
    return dict(suite="controls", reason=name, text=altered, request=None)


def previous():
    primary = json.loads(diverse12.PRIMARY.read_text())["rows"]
    prior = json.loads((PREVIOUS / "diverse.json").read_text())["rows"]
    for i, row in enumerate(prior):
        source = primary[i] if i < len(primary) else row
        yield dict(
            suite=row["suite"],
            text=source["text"],
            request=source.get("request"),
            prior=row["scores"],
        )


def codes(text, vocab):
    return tuple(vocab.get(t.word, 1) for t in model13.scan(text))


def challenge(train, prior, vocab):
    r = Random(1319)
    orders = {keys.order(x["request"]) for x in train}
    occupied = {keys.graph_key(x["request"]) for x in train + prior}
    seen = {codes(x["text"], vocab) for x in train + prior}
    for n in range(4, 9):
        choices = [ops for ops in product(m.OPS[1:], repeat=n) if ops not in orders]
        require(bool(choices), "No unseen orders")
        r.shuffle(choices)
        # The short-design space can contain fewer than twelve unseen orders.
        for i in range(12):
            ops = choices[i % len(choices)]
            q = data.render(r, ops=ops)["request"]
            graph = keys.graph_key(q)
            require(graph not in occupied, "Repeated graph")
            occupied.add(graph)
            direct = describe(q, r, reordered=False)
            alt = describe(q, r, reordered=True)
            pair = f"{n}-{i}"
            for suite, row in (("new_prefix", direct), ("new_reordered", alt)):
                code = codes(row["text"], vocab)
                require(code not in seen, "Repeated reader input")
                seen.add(code)
                yield dict(suite=suite, pair=pair, text=row["text"], request=q)
            yield control(direct, i) | dict(pair=pair)


def audit(train):
    old = list(data.public_rows())
    report = json.loads((PREVIOUS / "corpus12.json").read_text())
    require(
        model11_audit.digest(old) == report["training_sha256"] and report["passed"] == len(old),
        "Incomplete Gen-12 solid audit",
    )
    lengths = []
    for a, b in zip(train, old, strict=True):
        require(a["request"] == b["request"], "Training graph drift")
        require(model13.validate_labels(a) == a["spans"], "Training span drift")
        lengths.append([len(reader.scan(a["text"])) for reader in (model12, model13)])
    digest = model11_audit.digest(train)
    require(
        digest == json.loads((PREVIOUS / "diverse.json").read_text())["training_sha256"],
        "Unmatched wording",
    )
    return dict(
        n=len(train),
        training_sha256=digest,
        source_graph_audit_sha256=scaling12.digest(PREVIOUS / "corpus12.json"),
        mean_tokens=dict(
            zip(("raw", "normalized"), [sum(xs) / len(xs) for xs in zip(*lengths)], strict=True)
        ),
    )


def run(jobs=1):
    torch.set_num_threads(1)
    train = list(model13_train.training())
    training = audit(train)
    prior = list(previous())
    net, vocab = model13.load()
    fresh = list(challenge(train, prior, vocab))
    pairs = [r for r in fresh if r["suite"] == "new_prefix"]
    with ProcessPoolExecutor(jobs) as pool:
        edits = dict(
            zip((r["pair"] for r in pairs), pool.map(scaling11.geometry, pairs), strict=True)
        )
    rows = []
    for i, row in enumerate(prior + fresh):
        scores = {name: scaling12.evaluate(row, *args) for name, args in READERS.items()}
        if "prior" in row:
            require(
                all(scores[k] == row["prior"][k] for k in ("large", "diverse")),
                "Historical baseline drift",
            )
            record = dict(previous_index=i, suite=row["suite"])
        else:
            record = row
        rows.append(record | dict(scores=scores))
    totals = {}
    for suite in sorted({row["suite"] for row in rows}):
        group = [row for row in rows if row["suite"] == suite]
        totals[suite] = dict(
            n=len(group), **{k: dict(Counter(row["scores"][k] for row in group)) for k in READERS}
        )
    return dict(
        scope="Prior suites are development diagnostics indexed into Gen-12 diverse.json. The two new generated wording families share targets. All 60 new operation orders are absent from training. Controls require refusal. No human prompts are claimed.",
        criterion="Exact named graph plus replay. Wrong includes any accepted control. New paired targets pass nominal and edited OCCT comparisons. Unconstrained disables decoder pins and retains evidence checks.",
        unique_new_orders=len({keys.order(r["request"]) for r in pairs}),
        training=training,
        parameters=sum(p.numel() for p in net.parameters()),
        weights={path.name: scaling12.digest(path) for _, path, _ in READERS.values()},
        previous_sha256=scaling12.digest(PREVIOUS / "diverse.json"),
        primary_sha256=scaling12.digest(diverse12.PRIMARY),
        new_inputs_sha256=model11_audit.digest(fresh),
        edits=edits,
        totals=totals,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), sort_keys=True, indent=2, allow_nan=False))
