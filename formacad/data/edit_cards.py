"""Collect independent descriptions of synthetic before/after CAD edits locally."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import formacad.models.edit_generator as edit_generator_module
import formacad.data.edit_examples as edit_examples_module
import formacad.cli.gallery as gallery_module
from formacad.eval.edit_scores import edited
from formacad.data.sources import unique
from formacad.data.mesh_io import check

SCHEMA = "formacad.private.edits20.v1"


def operation(recipe):
    if not recipe["openings"]:
        return "solid"
    return "cavity" if recipe["floor_index"] else "through"


def _pairs(split, *, legacy=False):
    check(split in ("train", "test"), "unknown split")
    result = []
    for i in range(6):
        before, ratio, _ = edit_examples_module.design(10000 + i, split == "test")
        source = operation(before)
        # The original kit used the loop index, ignoring the design seed offset.
        # Recreate those IDs only to recover reviewed responses from old forms.
        if legacy:
            target = edit_generator_module.KINDS[(i + 1 + i // 3) % 3]
        else:
            direction = -1 if i < 3 else 1
            target = edit_generator_module.KINDS[
                (edit_generator_module.KINDS.index(source) + direction) % 3
            ]
        after = edited(before, ratio, target)
        pair = dict(before=before, after=after)
        key = hashlib.sha256(json.dumps(pair, sort_keys=True).encode()).hexdigest()
        result.append(dict(id=key, target=target, **pair))
    return result


def cards(split):
    pairs = _pairs(split)
    changes = {(operation(r["before"]), operation(r["after"])) for r in pairs}
    check(
        changes
        == {
            (a, b)
            for a in edit_generator_module.KINDS
            for b in edit_generator_module.KINDS
            if a != b
        },
        "kit must cover all six distinct opening edits",
    )
    return pairs


def _validate(batches, *, legacy=False):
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
        pairs = _pairs(split, legacy=True) if legacy else cards(split)
        refs = {r["id"]: r for r in pairs}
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


def validate(batches):
    return _validate(batches)


def render(split, previous=None, keep=()):
    page = (Path(__file__).resolve().parents[2] / "scripts/cards20.html").read_text()
    items = [{k: v for k, v in c.items() if k != "target"} for c in cards(split)]
    author = ""
    if previous is not None:
        check(previous.get("split") == split, "cannot transfer between splits")
        rows = _validate([previous], legacy=True)
        author = previous["author"]
        by_id = {row["id"]: row["text"] for row in rows}
        for number in keep:
            check(1 <= number <= len(items), "invalid card number")
            item = items[number - 1]
            check(item["id"] in by_id, "cannot reuse an answer for changed geometry")
            item["saved"] = by_id[item["id"]]
    else:
        check(not keep, "supply the previous response file")
    return page.replace(
        "/*DATA*/",
        gallery_module.inline(dict(schema=SCHEMA, split=split, items=items, author=author)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--kit", choices=["train", "test"])
    group.add_argument("--collect", type=Path, nargs="+")
    parser.add_argument(
        "--previous", type=Path, help="Original six-card response file for a corrected private kit"
    )
    parser.add_argument(
        "--keep",
        type=int,
        nargs="+",
        default=[],
        help="Reviewed card numbers to retain when both geometry IDs match",
    )
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    os.umask(0o077)
    if a.kit:
        previous = (
            json.loads(a.previous.read_text(), object_pairs_hook=unique) if a.previous else None
        )
        content = render(a.kit, previous, a.keep)
    else:
        check(not a.previous and not a.keep, "use --previous and --keep only with --kit")
        rows = validate([json.loads(p.read_text(), object_pairs_hook=unique) for p in a.collect])
        content = "".join(json.dumps(r) + "\n" for r in rows)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(content)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {"g": "edit_generator_module", "data": "edit_examples_module", "gallery17": "gallery_module"},
)
