"""Pair private contributor descriptions with reviewed, executable multi-feature requests."""

import argparse
import json
from pathlib import Path
import re

from . import search4, whole7 as w, whole7_data as data, whole7_train
from .human4_intake import unique_object
from .hybrid_native import require

SCHEMA = "formacad.private.program.v1"
FLAGS = ("human_authored", "rights_confirmed", "consent_local_use")
FIELDS = {"schema", "split", "author", "layout", "text", "request", *FLAGS}


def wording(text):
    # Retain signs and decimal points when comparing numeric values.
    return tuple(re.findall(r"[a-z]+|[+-]?(?:\d+(?:\.\d+)?|\.\d+)", text.lower()))


def validate(row, split, *, explicit_train=True):
    require(
        isinstance(row, dict) and set(row) == FIELDS and row["schema"] == SCHEMA,
        "Use the Gen-7 private form",
    )
    require(row["split"] == split and split in {"train", "test"}, "Respect the contributor's split")
    require(all(row[k] is True for k in FLAGS), "Authorship, rights and permission are required")
    for key in ("author", "layout"):
        require(
            isinstance(row[key], str) and re.fullmatch("[a-zA-Z0-9_-]{2,40}", row[key]),
            "Use anonymous codes",
        )
    text = row["text"]
    require(
        isinstance(text, str)
        and 5 <= len(text.strip()) <= 3000
        and wording(text)
        and not re.search(r"https?://|@|[\x00-\x08]", text, re.I),
        "Use a short description without contact details",
    )
    req = row["request"]
    require(
        isinstance(req, dict)
        and isinstance(req.get("features"), list)
        and 2 <= len(req["features"]) <= 3
        and all(
            isinstance(f, dict) and f.get("kind") in tuple(w.FIELDS)[1:] for f in req["features"]
        )
        and req.get("edits") == []
        and "finish" not in req,
        "Expected a reviewed two- or three-feature request",
    )
    # Test text is allowed to fall outside the grammar. Keep refusals in its denominator.
    if split == "train" and explicit_train:
        data.supervise(text, req)
    else:
        # Both decoders share this graph format regardless of the wording.
        ops = ["plate", *order(req)]
        args = []
        for i, op in enumerate(ops):
            for field in w.FIELDS[op]:
                key = w.name(i, field)
                if key in req["parameters"]:
                    value = [str(req["parameters"][key]), "mm"]
                    link = "copy"
                else:
                    ref = req.get("relations", {}).get(key, {})
                    match = re.fullmatch(r"f([12])_" + field, ref.get("source", ""))
                    require(match is not None, "Use canonical feature parameter names")
                    link = ("opposite" if ref.get("scale") == -1 else "same") + match[1]
                    value = None
                args.append(dict(owner=i, field=field, link=link, value=value))
        require(
            w.lower(dict(operations=ops, arguments=args))["request"] == req,
            "Noncanonical graph",
        )
    search4.solid(req)
    return row


def order(req):
    return tuple(f["kind"] for f in req["features"])


def graph_key(req):
    # Immutable structural equality treats 8 and 8.0 as the same dimension.
    if isinstance(req, dict):
        return tuple((k, graph_key(v)) for k, v in sorted(req.items()))
    if isinstance(req, list):
        return tuple(map(graph_key, req))
    return req


def public_rows():
    from . import wording7

    yield from data.training()
    yield from wording7.inputs()


def collect(train, test):
    owners = {}
    seen = set()
    public_graphs = set()
    for r in public_rows():
        seen.add(wording(r["text"]))
        if r.get("request") is not None:
            public_graphs.add(graph_key(r["request"]))
    sets = {"train": [], "test": []}
    for split, paths in (("train", train), ("test", test)):
        for path in paths:
            for line in path.read_text(encoding="utf8").splitlines():
                if not line.strip():
                    continue
                require(len(line) <= 32000, "Oversized contribution")
                r = validate(json.loads(line, object_pairs_hook=unique_object), split)
                key = wording(r["text"])
                require(key not in seen, "Repeated or public wording")
                seen.add(key)
                req = r["request"]
                require(graph_key(req) not in public_graphs, "Public synthetic graph")
                ops = order(req)
                require(
                    split != "train" or ops not in data.HELD, "Reserved public evaluation order"
                )
                for k, v in [
                    ("author", r["author"].lower()),
                    ("layout", r["layout"].lower()),
                    ("order", ops),
                ]:
                    require(
                        owners.setdefault((k, v), split) == split,
                        "Writer, layout or operation order crosses splits",
                    )
                sets[split].append(dict(text=r["text"], request=req))
    require(all(sets.values()), "Supply independent training and test records")
    return sets["train"], sets["test"]


def score(rows, path):
    totals = dict(total=len(rows), exact=0, wrong=0, refused=0)
    for row in rows:
        try:
            predicted = w.predict(row["text"], path)["request"]
            search4.solid(predicted)
        except ValueError:
            totals["refused"] += 1
        else:
            totals["exact" if predicted == row["request"] else "wrong"] += 1
    return totals


def fit(train, test, out):
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    path = out / "whole7.pt"
    before = score(test, w.WEIGHTS)
    whole7_train.train(path, extra=train)
    report = dict(
        scope="private local use only",
        train=len(train),
        test_unseen_synthetic_orders=sum(order(r["request"]) in data.HELD for r in test),
        before=before,
        after=score(test, path),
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
        help="Confirm permissions, labels, split and benchmark overlap reviewed",
    )
    a = p.parse_args()
    train, test = collect(a.train, a.test)
    if a.output:
        require(a.reviewed, "Review before fitting")
        print(fit(train, test, a.output))
    else:
        print("Validated", len(train), "training and", len(test), "test records")
