"""Validate reviewed private span labels, optionally refit locally and compare independent writers."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from . import human7_intake as old, model8, model8_train
from .hybrid_native import require

SCHEMA = "formacad.private.spans.v1"


def check_spans(row):
    """Reconstruct every literal from its exact text and its applicable unit before encoding."""
    text, req, spans = (row[k] for k in ("text", "request", "spans"))
    tokens = model8.scan(text)
    units = model8.units(tokens)
    anchors = {(t.start, t.end): i for i, t in enumerate(tokens)}

    def bounds(pair):
        require(
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(v) is int for v in pair)
            and 0 <= pair[0] < pair[1] <= len(text),
            "Expected a nonempty character range inside the submission",
        )
        return tuple(pair)

    def token(pair):
        index = anchors.get(bounds(pair))
        require(index is not None, "Select one complete model token")
        return index

    ops = ["plate", *old.order(req)]
    names = ["plate", *(f"f{i}" for i in range(1, len(ops)))]
    require(
        isinstance(spans, dict)
        and set(spans) == set(names) | set(req["parameters"]) | set(req.get("relations", {})),
        "Mark every operation and field exactly once",
    )
    starts = [token(spans[k]) for k in names]
    require(starts == sorted(set(starts)), "Mark distinct operations in design order")
    used = set()
    links = []
    ownership = dict(zip(starts, range(len(ops)), strict=True))
    args = []
    for owner, op in enumerate(ops):
        for field in old.w.FIELDS[op]:
            key = old.w.name(owner, field)
            label = spans[key]
            require(isinstance(label, dict), "Expected an annotated field")
            if key in req["parameters"]:
                require(set(label) == {"value", "unit"}, "Mark the signed number and its unit")
                index = token(label["value"])
                unit = token(label["unit"])
                require(
                    index in units and index not in used and units[index] == unit,
                    "Repeated number or incompatible unit span",
                )
                used.add(index)
                value = [text[slice(*label["value"])].replace("−", "-"), tokens[unit].word]
                link = "copy"
            else:
                require(set(label) == {"link"}, "Mark a relationship phrase")
                a, b = bounds(label["link"])
                require(
                    any(t.start == a for t in tokens) and any(t.end == b for t in tokens),
                    "Select whole relationship tokens",
                )
                index = next(i for i, t in enumerate(tokens) if t.start == a)
                links.append((a, b))
                ref = req["relations"][key]
                link = ("opposite" if ref["scale"] < 0 else "same") + ref["source"][1]
                for t in tokens:
                    if a <= t.start and t.end <= b and t.word in ("ref1", "ref2"):
                        require(t.word[-1] == link[-1], "Reference source disagrees with graph")
                value = None
            ownership[index] = owner
            args.append(dict(owner=owner, field=field, value=value, link=link))
    groups = [ownership[i] for i in sorted(ownership)]
    require(groups == sorted(groups), "Group each feature with its own arguments")
    require(used == {i for i, t in enumerate(tokens) if t.word == "<n>"}, "Unassigned measurement")
    for t in tokens:
        if t.word in ("ref1", "ref2") and text[t.start : t.end].isdigit():
            require(
                any(a <= t.start and t.end <= b for a, b in links), "Unassigned feature reference"
            )
    require(
        old.w.lower(dict(operations=ops, arguments=args))["request"] == req,
        "Literals and reviewed dimensions disagree",
    )
    # Apply the decoder's explicit evidence checks to the intended labels too.
    # It may extend inferred link evidence, so preserve the original reviewed offsets.
    _, labels = model8.encode_row(row)
    model8.check_links(tokens, [model8.TAGS[tag] for tag, _ in labels], ops, args, deepcopy(spans))


def validate(record, split):
    return reviewed(record, split, model8, check_spans)


def reviewed(record, split, reader, check):
    # Keep all original test descriptions, including ones the tokenizer cannot represent.
    require(isinstance(record, dict), "Expected a private contribution")
    if split == "test":
        source = record
    else:
        require(
            set(record) == {"schema", "submission", "spans", "reviewed"}
            and record["schema"] == SCHEMA
            and record["reviewed"] is True,
            "Training requires a reviewed annotation",
        )
        source = record["submission"]
    old.validate(source, split, explicit_train=False)
    row = {k: source[k] for k in ("text", "request")}
    if split == "train":
        require(
            not reader.BLOCK.search(row["text"]),
            "The reader always blocks this wording. Keep it for error analysis outside training.",
        )
        row["spans"] = record["spans"]
        check(row)
    return source, row


def public_rows():
    from .wording8 import fresh

    yield from fresh()
    yield from old.public_rows()


def words(row):
    return tuple(t.word for t in model8.scan(row["text"]))


def check_inputs(synthetic, train, test, tokenize=words):
    """Check both fitted vocabularies. Different words may share an unknown embedding."""
    public_vocab = set().union(*synthetic)
    private = [tokenize(row) for row in train]

    def check(vocab, training):
        seen = set(training)
        for row in test:
            try:
                tokens = tokenize(row)
            except ValueError:
                continue
            encoded = tuple(t if t in vocab else None for t in tokens)
            require(encoded not in seen, "Evaluation repeats a training input after tokenization")

    check(public_vocab, synthetic)
    check(public_vocab.union(*private), synthetic + private)


def collect(train, test):
    return partition(train, test, public_rows(), model8_train.public_rows(), validate, words)


def partition(train, test, public_rows, synthetic_rows, validator, tokenize):
    seen = set()
    public = set()

    def remember(row):
        seen.add(old.wording(row["text"]))
        if row.get("request"):
            public.add(old.graph_key(row["request"]))

    for row in public_rows:
        remember(row)
    synthetic = []
    for row in synthetic_rows:
        remember(row)
        synthetic.append(tokenize(row))
    owners = {}
    groups = {"train": [], "test": []}
    for split, paths in (("train", train), ("test", test)):
        for path in paths:
            with path.open(encoding="utf8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    require(len(line) <= 64000, "Oversized contribution")
                    source, row = validator(
                        json.loads(line, object_pairs_hook=old.unique_object), split
                    )
                    key = old.wording(row["text"])
                    require(key not in seen, "Repeated or public wording")
                    seen.add(key)
                    req = row["request"]
                    require(old.graph_key(req) not in public, "Public graph")
                    for tag in (
                        ("author", source["author"].lower()),
                        ("layout", source["layout"].lower()),
                        ("order", old.order(req)),
                    ):
                        require(
                            owners.setdefault(tag, split) == split,
                            "Writer, layout or operation order crosses splits",
                        )
                    groups[split].append(row)
    require(all(groups.values()), "Supply independent training and test records")
    check_inputs(synthetic, groups["train"], groups["test"], tokenize)
    return groups["train"], groups["test"]


def score(rows, path):
    totals = dict(total=len(rows), exact=0, wrong=0, refused=0)
    for row in rows:
        try:
            req = model8.predict(row["text"], path)["request"]
            old.search4.solid(req)
        except ValueError:
            totals["refused"] += 1
        else:
            totals["exact" if req == row["request"] else "wrong"] += 1
    return totals


def fit(train, test, out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = out / "model8.pt"
    before = score(test, model8.WEIGHTS)
    model8_train.train(path, extra=train)
    report = dict(
        scope="private local use only", train=len(train), before=before, after=score(test, path)
    )
    (out / "aggregate.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, nargs="+", required=True)
    p.add_argument("--test", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, help="Fresh private directory. Omit to validate only.")
    p.add_argument(
        "--reviewed",
        action="store_true",
        help="Confirm permission, labels, splits and overlap reviewed",
    )
    a = p.parse_args()
    train, test = collect(a.train, a.test)
    if a.output:
        require(a.reviewed, "Review before fitting")
        print(fit(train, test, a.output))
    else:
        print("Validated", len(train), "training and", len(test), "test records")
