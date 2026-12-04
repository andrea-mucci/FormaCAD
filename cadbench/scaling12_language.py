"""Post-hoc wording diagnostic. Swap stock descriptions without changing any dimensions."""

import argparse
from collections import Counter
import json

import torch

from . import scaling12 as study
from .scaling12_repeats import PRIMARY
from .hybrid_native import require


def variants(a, b):
    require(a["request"] == b["request"] and b["style"] == "rewrite", "Expected a matched pair")
    source, sep, body = a["text"].partition(". ")
    alt, sep2, other = b["text"].partition(". ")
    require(sep and sep2, "Missing boundary after plate dimensions")
    return {
        "original": a["text"],
        "plate_only": alt + sep + body,
        "features_only": source + sep + other,
        "both": b["text"],
    }


def summarize(rows):
    return {
        condition: {
            size: dict(Counter(row[condition][size] for row in rows)) for size in study.SIZES
        }
        for condition in rows[0]
    }


def run():
    torch.set_num_threads(1)
    baseline = json.loads(PRIMARY.read_text())["rows"]
    rows = []
    for a, b in zip(baseline[::2], baseline[1::2], strict=True):
        row = {}
        for condition, text in variants(a, b).items():
            row[condition] = {
                name: study.evaluate(a | dict(text=text), study.model, path, True)
                for name, path in study.SIZES.items()
            }
        for size in study.SIZES:
            require(
                row["original"][size] == a["scores"][size]
                and row["both"][size] == b["scores"][size],
                "Endpoint mismatch",
            )
        rows.append(row)
    return dict(
        primary_sha256=study.digest(PRIMARY),
        criterion="Post-hoc analysis with frozen weights. Each row uses a consecutive pair from scaling.json. The suffix 'only' indicates which wording changed from the training-style request. The target stays fixed.",
        totals=summarize(rows),
        rows=rows,
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run(), indent=2, sort_keys=True))
