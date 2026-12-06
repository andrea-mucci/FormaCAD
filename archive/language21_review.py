"""Record explicit reviewer decisions for one completed private writing kit."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from . import cards20
from .organic16 import blob, unique
from .organic16_mesh import check


def accept(raw, numbers):
    batch = json.loads(raw, object_pairs_hook=unique)
    check(batch["split"] == "train", "never promote evaluation answers")
    rows = {r["id"]: r for r in cards20.validate([batch])}
    cards = cards20.cards("train")
    check(
        numbers
        and len(set(numbers)) == len(numbers)
        and all(type(n) is int and 1 <= n <= len(cards) for n in numbers),
        "choose distinct reviewed card numbers",
    )
    accepted = []
    for n in sorted(numbers):
        row = rows[cards[n - 1]["id"]]
        row.update(
            card=n,
            decision="accepted",
            review_required=False,
            human_authored=True,
            eligible_for_exact_edit=True,
            source_operation=cards20.operation(row["before"]),
            submission_sha256=hashlib.sha256(raw).hexdigest(),
        )
        accepted.append(row)
    return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument(
        "--accept-reviewed",
        nargs="+",
        type=int,
        required=True,
        help="One-based card numbers individually checked for authorship, consent and semantic agreement",
    )
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    os.umask(0o077)
    rows = accept(blob(a.batch.parent, a.batch.name, 1024**2), a.accept_reviewed)
    with a.output.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
