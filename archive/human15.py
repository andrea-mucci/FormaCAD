"""Fit the section transformer locally from reviewed, partially labelled training cards."""

import argparse
import json
import os
from pathlib import Path

from . import fields15, human14_intake as intake, model15, model15_train
from .hybrid_native import require


def examples(prompt, labels):
    """One heading sequence plus a prefix per labelled pointer, as at inference."""
    _, blocks = fields15.read(prompt)
    names = [b["heading"] for b in blocks]
    require(
        set(labels) == {"operations", "counts", "sources"},
        "Expected operations, counts and sources.",
    )
    ops, counts, sources = (labels[k] for k in ("operations", "counts", "sources"))
    require(
        isinstance(ops, list)
        and isinstance(counts, list)
        and len(ops) == len(counts) == len(names)
        and isinstance(sources, dict),
        "Align labels with headings.",
    )
    rows = [dict(headings=names, operations=ops, counts=counts)]
    expanded = []
    features = []
    seen = set()
    for block, kind, count in zip(blocks, ops, counts, strict=True):
        require(kind is None or kind in fields15.FIELDS, "Unknown reviewed operation.")
        require(
            count is None or type(count) is int and count == len(block["parts"]) in (1, 2),
            "Review group size against positions.",
        )
        for part in block["parts"]:
            for field, item in part.items():
                key = f"f{len(expanded) + 1}_{field}"
                if key not in sources:
                    continue
                seen.add(key)
                source = sources[key]
                if source is None:
                    continue
                require(
                    "mm" not in item
                    and kind is not None
                    and field in (fields15.FIELDS[kind] | {"x", "y"}),
                    "Only label an expressed reference on a reviewed operation.",
                )
                require(
                    all(f["kind"] is not None for f in features),
                    "Review preceding operations for pointer labels.",
                )
                candidates, valid = fields15.sources(item["text"], field, features)
                require(
                    type(source) is int and source - 1 in valid,
                    "Review the named earlier source (one-based).",
                )
                rows.append(
                    dict(
                        headings=expanded.copy(),
                        references=[
                            dict(phrase=item["text"], candidates=candidates, source=source - 1)
                        ],
                    )
                )
            expanded.append(block["heading"])
            features.append(
                dict(
                    kind=kind, **{f: True for f in (fields15.FIELDS.get(kind, set()) | {"x", "y"})}
                )
            )
    require(seen == sources.keys(), "Unknown target field in review.")
    return rows


def collect(paths, review):
    rows = []
    seen = set()
    for path in paths:
        card = intake.read(path)
        pair = intake.submission(card, "train")
        key = card["response_sha256"]
        require(key not in seen and key in review, "Repeated or unreviewed submission.")
        seen.add(key)
        labels = review[key]
        require(
            labels.get("reviewed") is True and set(labels) == {"reviewed", "natural", "reordered"},
            "Review both descriptions first.",
        )
        for r in pair:
            rows.extend(examples(r["text"], labels[r["mode"]]))
    require(seen and seen == review.keys(), "Review and submission sets differ.")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", type=Path, nargs="+", required=True)
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="Fresh private directory")
    args = ap.parse_args()
    rows = collect(args.cards, json.loads(args.review.read_text()))
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    weights = args.output / "private.pt"
    before = model15_train.evaluate(model15.load(), rows)
    model15.finetune(rows, weights)
    after = model15_train.evaluate(model15.load(weights), rows)
    report = dict(
        scope="Training labels only. No independent evaluation.", before=before, after=after
    )
    with open(args.output / "fit.json", "x", opener=lambda p, f: os.open(p, f, 0o600)) as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
