"""Measure whether a change of drive direction changes the right components.

Read local JSONL pairs {a, b}, each side a complete synthetic request with
text, line and refs. Report role resolution separately from full completion.
There are no model calls. Neither arm sees the expected program or citations.
"""

import json
import sys
from collections import Counter

from formacad.eval import fcl_conversation as previous
from formacad.eval.fcl_assembly import CHANGES, ROLES
from formacad.eval.fcl_pairs import reference
from formacad.eval.fcl_partial import READERS
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.geometry import inspect_design
from formacad.fcl.spec import require


def _validate(pair, seen):
    require(type(pair) is dict and pair.keys() == {"a", "b"})
    programs = []
    for row in (pair["a"], pair["b"]):
        design, _ = reference(row)
        require(design.family == "transmission")
        inspect_design(design)
        values = dict(design.items)
        require(values.keys() == row["refs"].keys())
        require(row["text"] not in seen)
        seen.add(row["text"])
        programs.append(values)
    a, b = programs
    require(a["driver"] != a["driven"])
    require(b == a | dict(driver=a["driven"], driven=a["driver"]))
    return programs


def _read(reader, row, values):
    view = previous._observe(reader, row["text"], None)
    family, fields = previous._checked(view) if view else (None, {})
    truth = {k: (term, row["refs"][k]) for k, term in values.items()}
    correct = {k for k in truth if family == "transmission" and fields.get(k) == truth[k]}
    stats = previous._ordinary(row, view)
    return Counter(
        requests=1,
        failed=int(view is None),
        roles=int(ROLES <= correct),
        other_fields=len(correct - ROLES),
        other_complete=int(truth.keys() - ROLES <= correct),
        wrong_role_fields=len(ROLES.intersection(fields) - correct),
        wrong_fields=stats["errors"],
        clear=stats["clear_complete"],
    )


def score(lines):
    seen = set()
    totals = {arm: Counter() for arm in READERS}
    paired = Counter()
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 65536)
        pair = json.loads(raw, object_pairs_hook=unique)
        programs = _validate(pair, seen)
        resolved = {}
        for arm, reader in READERS.items():
            a, b = (_read(reader, pair[k], v) for k, v in zip(("a", "b"), programs, strict=True))
            total = totals[arm]
            total.update(a)
            total.update(b)
            total["pairs"] += 1
            resolved[arm] = bool(a["roles"] and b["roles"])
            total["roles_both"] += int(resolved[arm])
            total["clear_both"] += int(a["clear"] and b["clear"])
        paired[CHANGES[resolved["0.30"], resolved["0.31"]]] += 1
    require(seen)
    return totals | dict(paired_roles=paired)


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid direction pair. No partial score published.")
