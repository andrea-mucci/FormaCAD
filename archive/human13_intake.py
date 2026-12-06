"""Validate Gen-12 consent cards against Gen-13 and compare a private local fit."""

import argparse
import json
from pathlib import Path

from . import (
    human8_intake as partition,
    human9_intake as scoring,
    human12_intake as cards,
    model12_data,
    model13,
    model13_train,
    scaling13,
)
from .hybrid_native import require


def words(row):
    return tuple(t.word for t in model13.scan(row["text"]))


def public(synthetic):
    # Retain the original card exclusions and add the complete Gen-13 challenge.
    original = list(model12_data.public_rows())
    yield from original
    yield from cards.public(original)
    prior = list(scaling13.previous())
    yield from prior
    _, vocab = model13.load()
    yield from scaling13.challenge(synthetic, prior, vocab)


def validate(record, split):
    source, row = cards.validate(record, split)
    if split == "train":
        require(
            model13.validate_labels(row) == row["spans"], "Check the Gen-13 normalized annotation."
        )
    # Unrepresentable test responses must stay in the denominator.
    return source, row


def collect(train, test):
    synthetic = list(model13_train.training())
    return partition.partition(train, test, public(synthetic), synthetic, validate, words)


def compare(train, test, *, output=None, reviewed=False):
    require(output is None or reviewed is True, "Review consent, split and labels before fitting.")
    training, held_out = collect(train, test)
    # Check the baseline before scoring. A missing checkpoint must never count as a refusal.
    model13.load()
    if output is not None:
        return scoring.fit(training, held_out, output, reader=model13, trainer=model13_train)
    for row in held_out:
        scoring.reference(row["request"])
    return dict(train=scoring.counts(training), test=scoring.counts(held_out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, nargs="+", required=True, help="Reviewed training sheets")
    p.add_argument(
        "--test", type=Path, nargs="+", required=True, help="Unmodified evaluation responses"
    )
    p.add_argument(
        "--reviewed",
        action="store_true",
        help="Confirm consent, authorship, labels and independent splits",
    )
    p.add_argument(
        "--output", type=Path, help="Fit into a new private directory. Omit to validate only."
    )
    args = p.parse_args()
    try:
        report = compare(**vars(args))
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
