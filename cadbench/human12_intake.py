"""Collect voluntary long descriptions offline and compare a private retraining locally."""

import argparse
import json
from pathlib import Path
import re

from . import human7_intake as keys, human8_intake as partition, human9_intake as previous
from . import human12_cards as cards, model10, model12, model12_data, model12_train, scaling12
from .hybrid_native import require


def submission(row, split):
    fields = {"author", "text", "split", "layout", "schema", "design_sha256", *cards.FLAGS}
    require(
        isinstance(row, dict) and set(row) == fields and row["schema"] == cards.SCHEMA,
        "Expected a Gen-12 card response",
    )
    require(all(row[k] is True for k in cards.FLAGS), "Confirm authorship, permission and rights")
    require(
        isinstance(row["author"], str) and re.fullmatch(r"[a-zA-Z0-9_-]{2,40}", row["author"]),
        "Use an anonymous writer code",
    )
    text = row["text"]
    require(
        isinstance(text, str)
        and 5 <= len(text.strip()) <= 3000
        and keys.wording(text)
        and not re.search(r"@|https?://|[\x00-\x08]", text, re.I),
        "Use a short description without contact details",
    )
    card = next((c for c in cards.cards() if c["layout"] == row["layout"]), None)
    require(
        card
        and card["split"] == row["split"] == split
        and cards.identity(card) == row["design_sha256"],
        "Respect the assigned design and split",
    )
    return dict(
        text=text, request=card["request"], writer=row["author"].lower(), layout=row["layout"]
    )


def spans(row, marked):
    require(isinstance(marked, str), "Supply the marked text")
    raw = ""
    marks = {}
    start = 0
    for m in re.finditer(r"\[\[(\w+):(.+?)\]\]", marked, re.S):
        key, value = m.groups()
        require(key not in marks, "Mark each field once")
        raw += marked[start : m.start()]
        marks[key] = [len(raw), len(raw) + len(value)]
        raw += value
        start = m.end()
    require(raw + marked[start:] == row["text"], "Do not change the submitted wording")
    req = row["request"]
    expected = {
        "plate",
        *(f"f{i}" for i in range(1, len(req["features"]) + 1)),
        *req["parameters"],
        *req.get("relations", {}),
    }
    require(set(marks) == expected, "Mark the plate, features and every named dimension")
    ts = model12.scan(row["text"])
    units = model10.units(ts)
    indices = {tuple(t[:2]): i for i, t in enumerate(ts)}
    for key in req["parameters"]:
        pos = indices.get(tuple(marks[key]))
        require(pos in units, "Mark a complete number with an applicable unit")
        marks[key] = dict(value=marks[key], unit=list(ts[units[pos]][:2]))
    for key in req.get("relations", {}):
        marks[key] = dict(link=marks[key])
    evidence = model12.validate_labels(row | dict(spans=marks))
    require(evidence == marks, "Mark exact tokens and include the relationship source")
    return marks


def validate(record, split):
    if split == "test":
        return record, submission(record, split)
    require(
        isinstance(record, dict)
        and set(record) == {"submission", "marked", "reviewed"}
        and record["reviewed"] is True,
        "Review the training annotation",
    )
    source = record["submission"]
    row = submission(source, split)
    return source, row | dict(spans=spans(row, record["marked"]))


def words(row):
    return tuple(t.word for t in model12.scan(row["text"]))


def public(train):
    from . import wording12

    yield from wording12.inputs()
    vocab = {t: i + 2 for i, t in enumerate(sorted({w for row in train for w in words(row)}))}
    yield from scaling12.holdout(train, vocab)


def audit():
    """Check public card geometry and overlap without creating any participant data."""
    from . import scaling11

    synthetic = list(model12_data.public_rows())
    orders = {keys.order(row["request"]) for row in synthetic}
    seen = {
        keys.graph_key(row["request"])
        for row in [*synthetic, *public(synthetic)]
        if row.get("request")
    }
    rows = []
    private_orders = set()
    for card in cards.cards():
        req = card["request"]
        graph = keys.graph_key(req)
        order = keys.order(req)
        require(graph not in seen and order not in private_orders, "Repeated collection layout")
        seen.add(graph)
        private_orders.add(order)
        edit = scaling11.geometry(card)
        rows.append(
            dict(
                layout=card["layout"],
                design_sha256=cards.identity(card),
                features=len(order),
                links=len(req["relations"]),
                order_in_synthetic_training=order in orders,
                original_and_edited_verified=True,
                edit_mm=edit,
            )
        )
    return dict(
        scope="Blank collection cards with synthetic geometry. No participant data.", rows=rows
    )


def collect(train, test):
    synthetic = list(model12_data.public_rows())
    return partition.partition(train, test, public(synthetic), synthetic, validate, words)


def sheet(path, output):
    source = json.loads(path.read_text(), object_pairs_hook=keys.unique_object)
    row = submission(source, "train")
    with output.open("x") as stream:
        stream.write(
            json.dumps(
                dict(submission=source, marked=source["text"], reviewed=False), ensure_ascii=False
            )
            + "\n"
        )
    return row["request"]


def fit(train, test, output, size):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    baseline = scaling12.SIZES[size]
    path = output / baseline.name
    refs = [previous.reference(r["request"]) for r in test]
    before, old = previous.score(test, refs, baseline, model12)
    extra = [{k: r[k] for k in ("text", "request", "spans")} for r in train]
    model12_train.train(path, size=size, extra=extra)
    after, new = previous.score(test, refs, path, model12)
    report = dict(
        scope="Private local use only",
        size=size,
        train=previous.counts(train),
        test=previous.counts(test),
        before=before,
        after=after,
        gained=sum(b and not a for a, b in zip(old, new, strict=True)),
        lost=sum(a and not b for a, b in zip(old, new, strict=True)),
    )
    (output / "aggregate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("audit", help="Check geometry and public overlap for the ten blank cards")
    generate = sub.add_parser("cards", help="Create ten local offline forms")
    generate.add_argument("directory", type=Path)
    annotate = sub.add_parser("sheet", help="Start an annotation from one training response")
    annotate.add_argument("response", type=Path)
    annotate.add_argument("output", type=Path)
    cmd = sub.add_parser(
        "compare", help="Validate both splits. An output directory also requests a private fit."
    )
    cmd.add_argument("--train", nargs="+", type=Path, required=True)
    cmd.add_argument("--test", nargs="+", type=Path, required=True)
    cmd.add_argument(
        "--reviewed",
        action="store_true",
        help="Confirm consent, authorship, split and label review",
    )
    cmd.add_argument("--size", choices=tuple(scaling12.SIZES), default="small")
    cmd.add_argument("--output", type=Path)
    a = p.parse_args()
    try:
        if a.action == "cards":
            a.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
            for card in cards.cards():
                (a.directory / (card["layout"] + ".html")).write_text(cards.render(card))
            return
        if a.action == "audit":
            result = audit()
        elif a.action == "sheet":
            result = sheet(a.response, a.output)
        else:
            require(not a.output or a.reviewed, "Review both splits before fitting")
            train, test = collect(a.train, a.test)
            result = dict(train=previous.counts(train), test=previous.counts(test))
            if a.output:
                result = fit(train, test, a.output, a.size)
            else:
                for row in test:
                    previous.reference(row["request"])
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
