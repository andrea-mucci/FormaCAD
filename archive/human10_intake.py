"""Privately refit the larger Gen-10 reader on consented, reviewed request annotations."""

import argparse
from itertools import chain
import json
from pathlib import Path

from . import human9_intake as old, model10, model10_train, wording10
from .hybrid_native import require


def inference_words(row):
    ts = model10.scan(row["text"])
    return tuple(ts[i].word for i in model10._tokens(ts))


def collect(train, test):
    # The optimizer uses the original Gen-9 annotations and vocabulary. Also
    # check the shortened inference sequence against the actual training inputs.
    synthetic = list(old.model9_train.public_rows())
    public = chain(old.public_rows(), wording10.inputs())
    a, b = old.previous.partition(train, test, public, synthetic, old.validate, old.words)
    base = [old.words(row) for row in synthetic]
    for extra in ([], [old.words(row) for row in a]):
        seen = set(base + extra)
        vocab = set().union(*seen)
        for row in b:
            try:
                words = inference_words(row)
            except ValueError:
                continue
            encoded = tuple(t if t in vocab else None for t in words)
            require(encoded not in seen, "Gen-10 inference repeats a training input")
    return a, b


def fit(train, test, output):
    return old.fit(train, test, output, reader=model10, trainer=model10_train)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, nargs="+", required=True)
    p.add_argument("--test", type=Path, nargs="+", required=True)
    p.add_argument(
        "--reviewed", action="store_true", help="Confirm consent, labels and split review"
    )
    p.add_argument("--output", type=Path, help="Fresh private directory. Omit to validate only.")
    a = p.parse_args()
    train, test = collect(a.train, a.test)
    if a.output:
        require(a.reviewed, "Review before fitting")
        result = fit(train, test, a.output)
    else:
        for row in test:
            old.reference(row["request"])
        result = dict(train=old.counts(train), test=old.counts(test))
    print(json.dumps(result, indent=2))
