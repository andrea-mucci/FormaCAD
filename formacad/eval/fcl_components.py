"""Aggregate component identification and end-to-end decisions. Private JSONL on stdin."""

import argparse
import json
import re
import sys
from collections import Counter

from formacad.fcl.cardinality import CAPACITY, TERMS
from formacad.fcl.components import inventory
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.ground import segment
from formacad.fcl.planning import Planner
from formacad.fcl.projection import family_of
from formacad.fcl.spec import Design, require
from formacad.fcl.structured import Structured

from .fcl_pairs import score as pairs
from .fcl_requirements import fits, summary

READERS = {"prior": Planner, "candidate": Structured}


def identified(text, baseline=False):
    """Compare with independent per-noun matches using the old component lexicon."""
    try:
        if baseline:
            f = family_of(text)
            return f, {
                (part, p.index)
                for p in segment(text)
                for part in CAPACITY[f]
                if re.search(r"\b(?:" + TERMS.get(part, part + "s?") + r")\b", p.quote, re.I)
            }
        result = inventory(text)
        return result["family"], {
            (part["role"], m["sentence"])
            for op in result["operations"]
            for part in op["components"]
            for m in part["mentions"]
        }
    except ValueError:
        return None, set()


def labels(rows):
    counts = {"lexicon": Counter(), "inventory": Counter()}
    for row in rows:
        require(set(row) == {"text", "family", "roles"})
        text, f, gold = row["text"], row["family"], row["roles"]
        n = len(segment(text))
        require(f in CAPACITY and type(gold) is dict and gold)
        for k, ids in gold.items():
            require(k in CAPACITY[f] and type(ids) is list and ids and ids == sorted(set(ids)))
            require(all(type(i) is int and 1 <= i <= n for i in ids))
        expected = {(k, i) for k, ids in gold.items() for i in ids}
        for name, result in counts.items():
            family, actual = identified(text, baseline=name == "lexicon")
            result.update(
                requests=1,
                correct_family=int(family == f),
                complete=int(family == f and expected == actual),
                hits=len(actual & expected),
                extra=len(actual - expected),
                missed=len(expected - actual),
            )
    return counts


def score(lines, kind):
    require(kind in ("pairs", "fits", "components"))
    seen = set()
    rows = []
    for line in lines:
        require(type(line) is str and 0 < len(line) <= 32768)
        x = json.loads(line, object_pairs_hook=unique)
        require(type(x) is dict)
        if kind == "pairs":
            rows.append(line)
            continue
        for key in ("text", "explicit", "adversary") if kind == "fits" else ("text",):
            require(type(x[key]) is str and x[key] not in seen)
            seen.add(x[key])
        rows.append(x)
    require(rows)
    if kind == "pairs":
        return {k: pairs(rows, reader) for k, reader in READERS.items()}
    if kind == "components":
        return labels(rows)
    decisions = []
    for x in rows:
        f = Design.parse(x["line"]).family
        require(f in ("spindle", "transmission"))
        decisions.append(
            dict(family=f, identified=False, **{k: fits(x, cls) for k, cls in READERS.items()})
        )
    result = summary(decisions)
    del result["identified"]  # The independent labels have their own scoring mode.
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["components", "pairs", "fits"])
    try:
        print(json.dumps(score(sys.stdin, parser.parse_args().kind), sort_keys=True))
    except FAIL:
        sys.exit("Invalid panel. No partial score was published.")
