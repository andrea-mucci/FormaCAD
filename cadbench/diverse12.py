"""Post-hoc wording diversity experiment, separate from the frozen primary readers."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

import torch
from . import (
    human7_intake as keys,
    model9 as m,
    model9_train,
    model11_audit,
    model12,
    model12_audit,
    model12_data as data,
    model12_train,
    scaling11,
    scaling12,
)
from .hybrid_native import require

WEIGHTS = model12.WEIGHTS.with_name("model12_diverse.pt")
PRIMARY = Path(__file__).resolve().parents[1] / "results/gen12/scaling.json"


def describe(q, r, *, fresh=False):
    """Realize the *same* graph with more variation around each field anchor."""
    p = q["parameters"]
    a, b, c = [f"[{k}:{p[k]}]" for k in ("width", "depth", "thickness")]
    if fresh:
        header = f"The [plate:plate] needs to measure {a} across, {b} front to back, {c} thick, all in mm"
        leads = ["Moving on to a", "I also need a", "Include a"]
        numeric = ["{k} needs to be {v}", "specify {k} as {v}", "{k} comes to {v}"]
        linked = ["have its {k} be {v}", "make the {k} {v}"]
        joins = [", also ", ", with the "]
    else:
        header = r.choice(
            [
                f"My [plate:plate] is {a} wide, {b} deep, {c} thick, dimensions in mm",
                f"Build a [plate:plate] of width {a} depth {b} thickness {c} mm",
                f"Use this [plate:plate] measuring {a} by {b} by {c} mm",
                f"The [plate:plate] should be {a} mm wide and {b} mm deep with {c} mm thickness",
            ]
        )
        leads = [
            "For this",
            "Next I want a",
            "Please add a",
            "Place the next",
            "I need a",
            "Make a",
            "Add one",
        ]
        numeric = [
            "{k} is {v}",
            "set the {k} to {v}",
            "its {k} must be {v}",
            "{k} should stay at {v}",
            "give the {k} as {v}",
            "use {k} of {v}",
            "{k} fixed at {v}",
            "{k} {v}",
        ]
        linked = ["set its {k} {v}", "the {k} should be {v}", "{k} {v}", "keep the {k} {v}"]
        joins = [", ", ", and ", ", then ", ", with ", " and "]
    parts = [header]
    layout = []
    for i, f in enumerate(q["features"], 1):
        op = f["kind"]
        noun = m.NOUN[m.OPS.index(op)]
        values = []
        phrases = []
        for field in m.w.FIELDS[op]:
            key = f[field]
            if key in p:
                values.append(p[key])
                v = f"[{key}:{p[key]}]"
                pattern = r.choice(numeric)
            else:
                rel = q["relations"][key]
                j = int(rel["source"][1])
                neg = rel["scale"] < 0
                values.append(("-" if neg else "") + rel["source"])
                ref = r.choice([f"feature {j}", f"the {data.ORDINAL[j]}"])
                verb = r.choice(
                    ["opposite of", "negative of", "opposite to"]
                    if neg
                    else ["same as", "linked to", "tied to", "matching"]
                )
                v = f"[{key}:{verb} {ref}]"
                pattern = r.choice(linked)
            phrases.append(pattern.format(k="depth" if field == "recess" else field, v=v))
        r.shuffle(phrases)
        layout.append((op, *values))
        parts.append(f"{r.choice(leads)} [f{i}:{noun}], " + r.choice(joins).join(phrases))
    row = data.old.annotated(
        ". ".join(parts) + ".", layout, p["width"], p["depth"], p["thickness"], data.MAX
    )
    require(row["request"] == q, "Changed training target")
    model12_audit.check_labels(row)
    return row


def training():
    r = Random(1221)
    for i, row in enumerate(data.public_rows()):
        yield describe(row["request"], r) if i % 2 else row


def train(path, device):
    torch.set_num_threads(1)
    torch.manual_seed(1202)
    rows = [m.encode_row(row, scanner=data.scan) for row in training()]
    model9_train.fit(
        path,
        rows,
        len(rows),
        6,
        dict(**model12_train.SIZES["small"], max_features=data.MAX),
        lr=0.00085,
        device=device,
        batch_size=32,
    )


def fresh_tasks():
    r = Random(1227)
    for n in range(4, 9):
        for _ in range(12):
            base = data.render(r, ops=r.choices(m.OPS[1:], k=n))
            yield describe(base["request"], r, fresh=True)


def evaluate(path):
    torch.set_num_threads(1)
    primary = json.loads(PRIMARY.read_text())
    train = list(training())
    graphs = {keys.graph_key(row["request"]) for row in train + primary["rows"]}
    models = {"small": model12.SMALL, "large": model12.WEIGHTS, "diverse": path}

    def score(row):
        return {
            name: scaling12.evaluate(row, model12, weight, True) for name, weight in models.items()
        }

    rows = []
    for r in primary["rows"]:
        scores = score(r)
        require(all(scores[k] == r["scores"][k] for k in ("small", "large")), "Primary mismatch")
        rows.append(
            dict(suite="seen_diagnostic" if r["style"] == "rewrite" else "familiar", scores=scores)
        )
    for r in fresh_tasks():
        key = keys.graph_key(r["request"])
        require(key not in graphs, "Repeated graph")
        graphs.add(key)
        edit = scaling11.geometry(r)
        rows.append(
            dict(suite="fresh", text=r["text"], request=r["request"], edit=edit, scores=score(r))
        )
        # Remove the only literal stock thickness. Any returned graph is wrong.
        a, b = r["spans"]["thickness"]["value"]
        text = r["text"][:a] + r["text"][b:]
        rows.append(dict(suite="missing", text=text, scores=score(dict(text=text, request=None))))
    from . import cases12, prose11

    for r in [*prose11.inputs(), *(r for r in cases12.inputs() if r["suite"] == "new12_free")]:
        require(keys.graph_key(r["request"]) not in graphs, "Repeated free description graph")
        rows.append(
            dict(
                suite=r["suite"],
                text=r["text"],
                request=r["request"],
                edit=scaling11.geometry(r),
                scores=score(r),
            )
        )
    totals = {}
    for k in sorted({r["suite"] for r in rows}):
        g = [r for r in rows if r["suite"] == k]
        totals[k] = dict(n=len(g), **{v: dict(Counter(r["scores"][v] for r in g)) for v in models})
    net, _ = model12.load(path)
    return dict(
        scope="Post-hoc. The primary rewrite failures informed augmentation. Fresh is a separate generated template family.",
        training_sha256=model11_audit.digest(train),
        primary_sha256=scaling12.digest(PRIMARY),
        weights={p.name: scaling12.digest(p) for p in models.values()},
        parameters=sum(v.numel() for v in net.parameters()),
        totals=totals,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "evaluate"])
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    if args.action == "train":
        require(not args.weights.exists(), "Choose a new output path.")
        train(args.weights, args.device)
    else:
        print(json.dumps(evaluate(args.weights), indent=2, sort_keys=True, allow_nan=False))
