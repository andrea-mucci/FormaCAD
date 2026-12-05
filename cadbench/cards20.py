"""Collect independent descriptions of synthetic before/after CAD edits locally."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

from . import generate20 as g, generate20_data as data, gallery17
from .generate20_eval import edited
from .organic16 import unique
from .organic16_mesh import check

SCHEMA = "formacad.private.edits20.v1"


def cards(split):
    check(split in ("train", "test"), "unknown split")
    result = []
    for i in range(6):
        before, ratio, _ = data.design(10000 + i, split == "test")
        target = g.KINDS[(i + 1 + i // 3) % 3]
        after = edited(before, ratio, target)
        pair = dict(before=before, after=after)
        key = hashlib.sha256(json.dumps(pair, sort_keys=True).encode()).hexdigest()
        result.append(dict(id=key, target=target, **pair))
    return result


def validate(batches):
    seen = set()
    writers = {}
    paired = []
    for batch in batches:
        check(
            set(batch) == {"schema", "split", "author", "consent", "responses"}
            and batch["schema"] == SCHEMA
            and batch["consent"] is True,
            "invalid schema or missing consent",
        )
        author = batch["author"]
        check(
            isinstance(author, str) and re.fullmatch("[a-z0-9_-]{3,32}", author),
            "use a lowercase pseudonym",
        )
        split = batch["split"]
        check(writers.setdefault(author, split) == split, "writer crosses splits")
        refs = {r["id"]: r for r in cards(split)}
        responses = batch["responses"]
        check(isinstance(responses, list) and len(responses) == len(refs), "incomplete set")
        for row in responses:
            check(set(row) == {"id", "text"} and row["id"] in refs, "unknown or repeated pair")
            ref = refs.pop(row["id"])
            text = row["text"]
            check(isinstance(text, str) and 5 <= len(text.strip()) <= 800, "invalid description")
            identity = (author, row["id"])
            check(identity not in seen, "duplicate response")
            seen.add(identity)
            paired.append(
                dict(
                    **ref,
                    text=text,
                    author=author,
                    split=split,
                    consent_local_only=True,
                    review_required=True,
                )
            )
    check(paired, "empty submission")
    return paired


def render(split):
    page = (Path(__file__).resolve().parents[1] / "scripts/cards20.html").read_text()
    items = [{k: v for k, v in c.items() if k != "target"} for c in cards(split)]
    return page.replace("/*DATA*/", gallery17.inline(dict(schema=SCHEMA, split=split, items=items)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--kit", choices=["train", "test"])
    group.add_argument("--collect", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    os.umask(0o077)
    if a.kit:
        content = render(a.kit)
    else:
        rows = validate([json.loads(p.read_text(), object_pairs_hook=unique) for p in a.collect])
        content = "".join(json.dumps(r) + "\n" for r in rows)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(content)
