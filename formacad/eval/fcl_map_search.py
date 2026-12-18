"""Diagnostic upper bound on the need for a model to locate a closed pair.

Enumerate plausible four-sentence structures and keep a unique witness.
A match only licenses further verification. No measurement or direction is
derived here. Run on FCL/0.35 rows to measure structural coverage alone.
"""

import json
import re
import sys
from collections import Counter
from itertools import combinations, product

from formacad.eval import fcl_clause_map, fcl_relation_review
from formacad.fcl import map_review
from formacad.fcl.clause_map import AXES
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.drive_evidence import Member
from formacad.fcl.ground import segment
from formacad.fcl.spec import require

_ID = re.compile(r"\b[A-Z][A-Za-z0-9_]{0,31}\b")
_COUNT = re.compile(r"\b[1-9][0-9]{0,5}\b")


def _member(span):
    if not map_review._TOOTH.search(span.quote):
        return
    names = [name for name in _ID.findall(span.quote) if name.lower() not in map_review._DECL]
    counts = _COUNT.findall(span.quote)
    if len(names) == len(counts) == 1:
        try:
            return Member(names[0], counts[0], span.index)
        except FAIL:
            return


def locate(spans):
    """Bound the search by the four structural slots and six measurement slots."""
    require(4 <= len(spans) <= 4 + len(AXES))
    possible = [m for s in spans if (m := _member(s))]
    headers = [s.index for s in spans if map_review._HEADING.search(s.quote)]
    edges = [s.index for s in spans if map_review._CONTACT.search(s.quote)]
    witnesses = []
    for a, b in combinations(possible, 2):
        if a.name.lower() == b.name.lower() or a.count == b.count:
            continue
        for scope, mesh in product(headers, edges):
            if len({scope, mesh, a.sentence, b.sentence}) != 4:
                continue
            try:
                map_review._witnesses(spans, scope, (a, b), mesh)
            except FAIL:
                continue
            witnesses.append((scope, (a, b), mesh))
            require(len(witnesses) == 1)
    (claim,) = witnesses
    return claim


def score(lines):
    seen = set()
    counts = Counter()
    for line in lines:
        require(type(line) is str and 0 < len(line) <= 65536)
        row = json.loads(line, object_pairs_hook=unique)
        require(type(row) is dict and type(row["text"]) is str and row["text"] not in seen)
        seen.add(row["text"])
        spans = segment(row["text"])
        if set(row) == {"text", "group"}:
            require(type(row["group"]) is str and row["group"])
            target = None
            counts["controls"] += 1
        else:
            list(fcl_relation_review._branches({k: v for k, v in row.items() if k != "relation"}))
            ref = fcl_clause_map._reference(row)
            target = ref.scope, ref.members, ref.mesh
            counts["requests"] += 1
        try:
            claim = locate(spans)
        except FAIL:
            continue
        if target is None:
            counts["control_candidates"] += 1
        else:
            counts["correct" if claim == target else "incorrect"] += 1
    require(seen)
    return counts


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid search benchmark. No partial score published.")
