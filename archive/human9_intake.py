"""Fit the cross-feature reader on private annotations and evaluate unseen writers locally."""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import human8_intake as previous, model8_train, model9, model9_train, search4, wording8
from .design import build, compare_shapes
from .hybrid_native import require
from .unified_geometry import compile_graph, oracle


def check_spans(row):
    """A field may precede its owner or refer back after intervening operations."""
    text, req, spans = row["text"], row["request"], row["spans"]
    ts = model9.scan(text)
    positions = {(t.start, t.end): i for i, t in enumerate(ts)}
    units = model9.units(ts)

    def bounds(pair):
        require(
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(i) is int for i in pair)
            and 0 <= pair[0] < pair[1] <= len(text),
            "Mark a nonempty character range",
        )
        return tuple(pair)

    def index(pair):
        i = positions.get(bounds(pair))
        require(i is not None, "Select one complete token")
        return i

    names = ["plate", *(f"f{i}" for i in range(1, len(req["features"]) + 1))]
    relations = req.get("relations", {})
    require(
        isinstance(spans, dict)
        and set(spans) == set(names) | set(req["parameters"]) | set(relations),
        "Mark each operation and field once",
    )
    starts = [index(spans[key]) for key in names]
    require(starts == sorted(set(starts)), "Keep operation anchors in design order")
    for key in req["parameters"]:
        field = spans[key]
        require(
            isinstance(field, dict) and set(field) == {"value", "unit"}, "Mark both number and unit"
        )
        require(units.get(index(field["value"])) == index(field["unit"]), "Incompatible unit span")
    for key in relations:
        field = spans[key]
        require(isinstance(field, dict) and set(field) == {"link"}, "Mark the link phrase")
        a, b = bounds(field["link"])
        require(
            any(t.start == a for t in ts) and any(t.end == b for t in ts),
            "Select whole words for a link",
        )
    # Reconstruct the complete graph using the reader's own numeric conversions,
    # explicit owner/source evidence checks and the reviewed labels.
    evidence = model9.validate_labels(row)
    for key in relations:
        require(
            evidence[key]["link"][1] <= spans[key]["link"][1],
            "Include the explicit source in the relationship phrase",
        )


def validate(record, split):
    source, row = previous.reviewed(record, split, model9, check_spans)
    return source, row | dict(writer=source["author"].lower(), layout=source["layout"].lower())


def public_rows():
    from . import wording9

    yield from previous.public_rows()
    yield from model8_train.public_rows()
    yield from wording9.fresh()


def words(row):
    return tuple(t.word for t in model9.scan(row["text"]))


def collect(train, test):
    return previous.partition(
        train, test, public_rows(), model9_train.public_rows(), validate, words
    )


def reference(req):
    """Pick a small edit against the target before scoring either model."""
    nominal = oracle(req, {})
    changes = wording8.edits(req)
    for factor in (1, -1, 0.1, -0.1):
        edit = {
            k: req["parameters"][k] + factor * (v - req["parameters"][k])
            for k, v in changes.items()
        }
        try:
            graph = compile_graph(req | dict(edits=[edit]))
            edited = oracle(req, edit)
            valid = compare_shapes(build(graph, edit)[0], edited)["ok"]
        except Exception:
            continue
        if valid:
            return edit, nominal, edited
    raise ValueError("The reviewed reference cannot pass the edit check. Review it before fitting.")


def evaluate(row, refs, path, reader=model9):
    try:
        predicted = reader.predict(row["text"], path)["request"]
    except ValueError:
        return "refused", 0
    try:
        search4.solid(predicted)
    except Exception:
        return "invalid_solid", 0
    target = row["request"]
    links = sum(
        predicted.get("relations", {}).get(k) == v for k, v in target.get("relations", {}).items()
    )
    if predicted != target:
        return "wrong", links
    edit, nominal, edited = refs
    try:
        graph = compile_graph(predicted | dict(edits=[edit]))
        ok = all(
            compare_shapes(build(graph, e)[0], expected)["ok"]
            for e, expected in [(None, nominal), (edit, edited)]
        )
    except Exception:
        ok = False
    return ("verified" if ok else "geometry_failed"), links


def score(rows, refs, path, reader=model9):
    totals = dict.fromkeys(("verified", "wrong", "refused", "invalid_solid", "geometry_failed"), 0)
    writers = Counter()
    matched = Counter()
    links = 0
    outcomes = []
    for row, ref in zip(rows, refs, strict=True):
        result, correct = evaluate(row, ref, path, reader)
        totals[result] += 1
        links += correct
        writers[row["writer"]] += 1
        matched[row["writer"]] += result == "verified"
        outcomes.append(result == "verified")
    return totals | dict(
        matched_links=links,
        expected_links=sum(len(r["request"].get("relations", {})) for r in rows),
        mean_writer_verified=round(
            sum(matched[k] / n for k, n in writers.items()) / len(writers), 6
        ),
    ), outcomes


def counts(rows):
    return dict(
        rows=len(rows),
        writers=len({r["writer"] for r in rows}),
        layouts=len({r["layout"] for r in rows}),
    )


def fit(train, test, out, *, reader=model9, trainer=model9_train):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = out / reader.WEIGHTS.name
    refs = [reference(r["request"]) for r in test]
    before, old = score(test, refs, reader.WEIGHTS, reader)
    # Never pass contributor identifiers or any held-out submissions to the optimizer.
    extra = [{k: r[k] for k in ("text", "request", "spans")} for r in train]
    trainer.train(path, extra=extra)
    after, new = score(test, refs, path, reader)
    report = dict(
        scope="private local use only",
        train=counts(train),
        test=counts(test),
        before=before,
        after=after,
        gained=sum(b and not a for a, b in zip(old, new, strict=True)),
        lost=sum(a and not b for a, b in zip(old, new, strict=True)),
    )
    (out / "aggregate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, nargs="+", required=True)
    p.add_argument("--test", type=Path, nargs="+", required=True)
    p.add_argument(
        "--reviewed",
        action="store_true",
        help="Confirm consent, labels, split and overlap reviewed",
    )
    p.add_argument("--output", type=Path, help="Fresh private folder. Omit for validation only")
    a = p.parse_args()
    train, test = collect(a.train, a.test)
    if a.output:
        require(a.reviewed, "Review before fitting")
        result = fit(train, test, a.output)
    else:
        for row in test:
            reference(row["request"])
        result = dict(train=counts(train), test=counts(test))
    print(json.dumps(result, indent=2))
