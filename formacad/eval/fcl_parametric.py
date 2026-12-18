"""Aggregate local FCL equation and edit benchmarks. No requests in output.

Default JSONL rows have text, line, refs. Negative controls have text, family,
target. With --edits use line, driver, value, expected (edited FCL) for local
CAD execution. Invalid reference inputs abort the run without partial scores.
"""

import argparse
import json
import sys
from collections import Counter

from formacad.eval.fcl_pairs import reference
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.equations import review
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.parametric import describe, dimension_change, probe, trace
from formacad.fcl.spec import FIELDS, TERM, UNITS, Design, literal, require
from formacad.fcl.worksheet import worksheet

READERS = {"worksheet": worksheet, "equations": review}


def extract(reader, text):
    try:
        out = reader(text)
    except FAIL:
        return None, {}
    require(out["approved"] is False and "line" not in out and "key" not in out)
    fields = {
        row["field"]: (row["suggestion"], row["sentence"])
        for row in out["fields"]
        if "suggestion" in row
    }
    return out["family"], fields


def compare(row, family, fields):
    """Score links independently, then require all cited expressions for a complete graph."""
    if set(row) == {"text", "family", "target"}:
        require(row["family"] in FIELDS and row["target"] in FIELDS[row["family"]])
        return Counter(
            controls=1,
            target_suggested=int(row["target"] in fields),
            any_link=int(any(TERM.fullmatch(v) for v, _ in fields.values())),
        )
    d, _ = reference(row)
    inspect_design(d)
    require(row["refs"].keys() == set(FIELDS[d.family]))
    stats = Counter(cases=1, family=int(d.family == family))
    correct = set()
    for k, binding in d.items:
        kind = "link" if TERM.fullmatch(binding) else "literal"
        stats[kind + "s"] += 1
        if d.family == family and fields.get(k) == (binding, row["refs"][k]):
            stats[kind + "_correct"] += 1
            correct.add(k)
        else:
            stats[kind + "_wrong" if k in fields else kind + "_missing"] += 1
    stats["extra"] = len(fields.keys() - dict(d.items).keys())
    stats["complete"] = int(correct == dict(d.items).keys() == fields.keys())
    paths = trace(d)
    if paths:
        stats["linked_cases"] = 1
        stats["all_links"] = int(paths.keys() <= correct)
    for path in paths.values():
        if len(path["path"]) >= 3:
            stats["chains"] += 1
            stats["chain_links"] += int(set(path["path"][:-1]) <= correct)
            stats["chain_including_input"] += int(set(path["path"]) <= correct)
    return stats


def edit(row):
    require(set(row) == {"line", "driver", "value", "expected"})
    before, expected = Design.parse(row["line"]), Design.parse(row["expected"])
    inspect_design(before)
    inspect_design(expected)
    field, value = row["driver"], row["value"]
    require(type(field) is str and field in describe(before)["inputs"] and UNITS[field] == "mm")
    require(type(value) is str and literal(value) != dict(before.items)[field])
    require(
        expected.family == before.family
        and dict(expected.items) == dict(before.items) | {field: literal(value)}
    )
    stats = Counter(edits=1)
    try:
        after, _ = dimension_change(before, before.rev, row["driver"], row["value"])
        if after != expected:
            stats["mismatch"] += 1
            return stats
        stats["exact_program"] += 1
        out = probe(describe(before), before.rev, row["driver"], row["value"])
        require(out["approved"] is False and out["edited"] == expected.line)
        stats["measured"] += 1
        stats["indirect"] += int(bool(out["geometry"]["indirect_fields"]))
    except FAIL:
        stats["held"] += 1
    return stats


def score(lines, edits=False):
    totals = {k: Counter() for k in (["geometry"] if edits else READERS)}
    seen = set()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 32768)
        row = json.loads(raw, object_pairs_hook=unique)
        require(type(row) is dict)
        if edits:
            require(type(row["value"]) is str and type(row["driver"]) is str)
            key = (Design.parse(row["line"]).line, row["driver"], literal(row["value"]))
            require(key not in seen)
            seen.add(key)
            totals["geometry"].update(edit(row))
        else:
            text = row["text"]
            segment(text)
            require(text not in seen)
            seen.add(text)
            for name, reader in READERS.items():
                totals[name].update(compare(row, *extract(reader, text)))
    require(seen)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--edits", action="store_true", help="build and measure both endpoints locally"
    )
    try:
        print(json.dumps(score(sys.stdin, parser.parse_args().edits), sort_keys=True))
    except FAIL:
        sys.exit("Invalid benchmark input. No partial score published.")
