"""Compare order sensitivity with matched graph identities, wording and decoder settings."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
import json
from pathlib import Path
from random import Random

import torch

from . import (
    human7_intake as keys,
    model9 as m,
    model11_audit,
    model12_data as data,
    model13,
    model14,
    model14_train,
    scaling11,
    scaling12,
)
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1] / "results"
PRIOR = ROOT / "gen13/language_combined.json"
INPUT = ROOT / "gen14/language_inputs.json"
LEGACY = model14.WEIGHTS.with_name("model14_legacy.pt")
READERS = {
    "gen13": (model13, model13.WEIGHTS, True),
    "shuffle_only": (model13, LEGACY, True),
    "gen14": (model14, model14.WEIGHTS, True),
    "unconstrained": (model14, model14.WEIGHTS, False),
}


def previous():
    require(
        scaling12.digest(PRIOR)
        == "e2c2e793e91d3f147878d0f5b17760657d175f3afb2bd703a01a2d68ef1b2bd5",
        "Changed previous challenge",
    )
    for row in json.loads(PRIOR.read_text())["rows"]:
        yield dict(suite="previous_" + row["suite"], text=row["text"], request=row["request"])


def codes(row, vocab):
    return tuple(vocab.get(t.word, 1) for t in model14.scan(row["text"]))


def audit(train):
    old = list(data.public_rows())
    path = ROOT / "gen12/corpus12.json"
    report = json.loads(path.read_text())
    require(
        model11_audit.digest(old) == report["training_sha256"] and report["passed"] == len(old),
        "Incomplete source geometry audit",
    )
    for a, b in zip(train, old, strict=True):
        require(a["request"] == b["request"], "Training graph drift")
        require(model14.validate_labels(a) == a["spans"], "Training span drift")
    return dict(
        n=len(train),
        training_sha256=model11_audit.digest(train),
        source_graph_audit_sha256=scaling12.digest(path),
    )


def score(row):
    scores = {name: scaling12.evaluate(row, *args) for name, args in READERS.items()}
    return row | dict(scores=scores)


def stability(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["suite"].startswith("order_"):
            groups[row["pair"]].append(row)
    require(all(len(group) == 6 for group in groups.values()), "Incomplete permutation group")
    return {
        k: dict(
            all_six=sum(all(x["scores"][k] == "exact" for x in group) for group in groups.values()),
            layouts=len(groups),
        )
        for k in READERS
    }


def run(jobs):
    torch.set_num_threads(1)
    train = list(model14_train.training())
    prior = list(previous())
    net, vocab = model14.load()
    fresh = list(challenge(train, prior, vocab))
    require(fresh == json.loads(INPUT.read_text()), "Changed challenge")
    seen = {codes(x, vocab) for x in train}
    require(
        all(codes(x, vocab) not in seen for x in fresh if x["request"]),
        "Repeated encoded training request",
    )
    pairs = [r for r in fresh if r["suite"] == "order_wdt"]
    with ProcessPoolExecutor(jobs) as pool:
        edits = dict(
            zip((r["pair"] for r in pairs), pool.map(scaling11.geometry, pairs), strict=True)
        )
        rows = list(pool.map(score, prior + fresh))
    totals = {}
    for suite in sorted({r["suite"] for r in rows}):
        group = [r for r in rows if r["suite"] == suite]
        totals[suite] = dict(
            n=len(group), **{k: dict(Counter(r["scores"][k] for r in group)) for k in READERS}
        )
    return dict(
        scope="Synthetic permutations, prose and controls share 30 new targets. Earlier cases are development diagnostics. No participant prompts.",
        criterion="Exact named graph and replay. New reference solids checked before and after an edit. Refusal is correct on controls. Unconstrained disables decoder pins and retains evidence checks.",
        training=audit(train),
        parameters=sum(p.numel() for p in net.parameters()),
        weights={p.name: scaling12.digest(p) for _, p, _ in READERS.values()},
        inputs_sha256=scaling12.digest(INPUT),
        previous_sha256=scaling12.digest(PRIOR),
        edits=edits,
        totals=totals,
        stability=stability(rows),
        rows=rows,
    )


def describe(q, r, index):
    """Keep the complete feature body identical across the six stock orders."""
    p = q["parameters"]
    stock = {}
    for k, a in zip(("width", "depth", "thickness"), ("wide", "deep", "thick"), strict=True):
        v = f"{p[k]} mm"
        stock[k[0]] = [f"{k} of {v}", f"{v} {a}", f"{v} for the {k}"][index % 3]
    notes = []
    prose = []
    for i, f in enumerate(q["features"], 1):
        kind = f["kind"]
        noun = r.choice(data.NAMES[kind])
        fields = []
        natural = []
        for field in m.w.FIELDS[kind]:
            key = f[field]
            label = "depth" if field == "recess" else field
            if key in p:
                amount = f"{p[key]} mm"
                suffix = data.AFTER.get(field)
                options = [f"{label} needs to be {amount}", f"{amount} for the {label}"]
                if suffix:
                    options.append(f"{amount} {suffix}")
                fields.append(r.choice(options))
                if suffix:
                    natural.append(f"{amount} {suffix}")
                else:
                    natural.append(f"{label.upper()} at {amount}")
            else:
                link = q["relations"][key]
                source = int(link["source"].split("_")[0][1:])
                ref = r.choice([f"feature {source}", f"the {data.ORDINAL[source]}"])
                neg = link["scale"] < 0
                verb = r.choice(
                    ["opposite to", "negative of"] if neg else ["coupled to", "tied to", "matching"]
                )
                fields.append(f"{label} should stay {verb} {ref}")
                natural.append(
                    f"its {label} {'opposite to' if neg else 'following'} feature {source}"
                )
        r.shuffle(fields)
        lead = r.choice(
            ["The drawing needs", "Please machine", "For this fixture include", "I would also like"]
        )
        notes.append(f"{lead} a {noun}, " + ", ".join(fields))
        # A distinct discourse style, including possessives and less rigid
        # lead-ins. Keep explicit dimension names and 1-based references.
        r.shuffle(natural)
        lead = (
            "First I'd like"
            if i == 1
            else r.choice(["Can you also give me", "I could use", "After that, put in"])
        )
        prose.append(f"{lead} a {noun} with " + ", ".join(natural[:-1]) + " and " + natural[-1])
    body = ". ".join(notes) + "."
    for perm in permutations("wdt"):
        header = "For my drawing, use a plate with " + ", ".join(stock[k] for k in perm)
        yield "order_" + "".join(perm), header + ". " + body, q
    yield (
        "prose",
        f"The plate needs to be {p['depth']} mm deep and {p['thickness']} mm thick, with an overall width of {p['width']} mm. "
        + ". ".join(prose)
        + ".",
        q,
    )
    altered = stock.copy()
    if index % 3 == 0:
        del altered["w"]
    elif index % 3 == 1:
        altered["w"] = stock["w"].replace("wide", "deep")
    else:
        altered["t"] = stock["t"].replace(" mm ", " mm cm ")
    yield (
        "controls",
        "For my drawing, use a plate with " + ", ".join(altered.values()) + ". " + body,
        None,
    )


def challenge(train, prior, vocab):
    r = Random(1407)
    orders = {keys.order(x["request"]) for x in train}
    old_orders = {keys.order(x["request"]) for x in prior if x["request"]}
    occupied = {keys.graph_key(x["request"]) for x in train + prior}
    normalized = set()
    for x in prior:
        try:
            normalized.add(codes(x, vocab))
        except ValueError:
            # Rejected before token encoding, so no embedding sequence exists.
            continue
    for n in range(4, 9):
        choices = [ops for ops in product(m.OPS[1:], repeat=n) if ops not in orders]
        r.shuffle(choices)
        choices.sort(key=lambda ops: ops in old_orders)
        require(choices, "No untrained order")
        for i in range(6):
            q = data.render(r, ops=choices[i % len(choices)])["request"]
            graph = keys.graph_key(q)
            require(graph not in occupied, "Repeated target")
            occupied.add(graph)
            for suite, text, target in describe(q, r, i):
                row = dict(suite=suite, pair=f"{n}-{i}", text=text, request=target)
                if target:
                    code = codes(row, vocab)
                    require(code not in normalized, "Repeated encoded request")
                    normalized.add(code)
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.inputs:
        result = list(challenge(list(data.public_rows()), list(previous()), model14.load()[1]))
    else:
        result = run(args.jobs)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
