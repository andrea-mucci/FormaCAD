"""Separate fitting, leave-one-design-out review and synthetic checks for opening edits."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cadquery as cq
import torch

from . import cards20, edit20, language21 as lang, language21_train as train, loft19
from .organic16 import write
from .organic16_mesh import check


def totals(pairs):
    return dict(
        attempts=len(pairs),
        raw_correct=sum(d["predicted"] == expected for d, expected in pairs),
        routed_correct=sum(d["target"] == expected for d, expected in pairs),
        proposed_correct=sum(
            d["action"] == "propose" and d["target"] == expected for d, expected in pairs
        ),
        proposed_wrong=sum(
            d["action"] == "propose" and d["target"] != expected for d, expected in pairs
        ),
        asked=sum(d["action"] == "ask" for d, _ in pairs),
    )


def synthetic(model):
    recipes = {cards20.operation(r["before"]): r["before"] for r in cards20.cards("test")}
    clear = []
    ambiguous = []
    for source, text, target in train.synthetic(probes=True):
        decision = lang.route(model, recipes[source], text)
        if target == "ask":
            ambiguous.append(decision["action"] == "ask")
        else:
            clear.append((decision, target))
    return dict(clear=totals(clear), ambiguous=len(ambiguous), ambiguous_asked=sum(ambiguous))


def holdout(rows, row):
    # Remove all writers on this geometry and exact token repeats on other cards.
    return [
        r for r in rows if r["id"] != row["id"] and lang.words(r["text"]) != lang.words(row["text"])
    ]


def geometry(model, row, out, native, decision):
    scale = None
    if decision["action"] == "ask":
        if decision["target"] != row["target"] or decision["source"] != "solid":
            return dict(exported=False)
        # Only here, after all unassisted decisions are recorded, supply the
        # reference answer to a sizing question. Never count this as automatic.
        scale = edit20.learned_ratio(row["after"])
    result = lang.execute(model, row["before"], row["text"], out, native, scale)
    if result["action"] != "propose":
        return dict(exported=False)
    ref = loft19.body(row["after"])
    actual = cq.importers.importStep(str(out / "part.step")).val()
    missing = ref.cut(actual).Volume()
    extra = actual.cut(ref).Volume()
    relative = (missing + extra) / ref.Volume()
    return dict(
        exported=True,
        reference_scale_supplied=scale is not None,
        missing_mm3=missing,
        extra_mm3=extra,
        relative_difference=relative,
        matched=result["target"] == row["target"] and relative < 1e-6,
        native_states=len(result["checks"].get("native", [])),
    )


def benchmark(path, directory, native):
    training = json.loads((directory / "training.json").read_text())
    check(
        training["review_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), "review changed"
    )
    check(
        training["weights_sha256"]
        == hashlib.sha256((directory / "model.pt").read_bytes()).hexdigest(),
        "checkpoint changed",
    )
    rows = train.reviewed(path)
    model = lang.load(directory / "model.pt")
    baseline = train.fit()
    folds = {}
    results = []
    for i, row in enumerate(rows):
        subset = holdout(rows, row)
        key = tuple((r["author"], r["id"]) for r in subset)
        if key not in folds:
            folds[key] = train.fit(subset)
        decisions = {
            name: lang.route(m, row["before"], row["text"])
            for name, m in [
                ("synthetic_only", baseline),
                ("leave_design_out", folds[key]),
                ("fitted", model),
            ]
        }
        results.append(
            dict(index=i, expected=row["target"], fold_train_count=len(subset), **decisions)
        )
    root = directory / "examples"
    root.mkdir(mode=0o700, exist_ok=False)
    for row, result in zip(rows, results, strict=True):
        result["geometry"] = geometry(
            model, row, root / str(result["index"]), native, result["fitted"]
        )
    summary = dict(
        comparison={
            name: totals([(r[name], r["expected"]) for r in results])
            for name in ("synthetic_only", "leave_design_out", "fitted")
        },
        synthetic_probes=dict(synthetic_only=synthetic(baseline), augmented=synthetic(model)),
        automatically_matched=sum(
            r["geometry"].get("matched", False) and not r["geometry"]["reference_scale_supplied"]
            for r in results
        ),
        assisted_matched=sum(
            r["geometry"].get("matched", False) and r["geometry"]["reference_scale_supplied"]
            for r in results
        ),
        native_states=sum(r["geometry"].get("native_states", 0) for r in results),
        scope="Private development only. The synthetic templates and guard design were informed by the task. Folds omit the evaluated pair and repeated token sequences. Writers may overlap. Geometry checks apply only to fitted decisions. Supplied scale comes from reference geometry after routing. No independent writer or arbitrary language claim.",
        rows=results,
    )
    write(directory / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    a = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    result = benchmark(a.reviewed, a.model, a.native)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
