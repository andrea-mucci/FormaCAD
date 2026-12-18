"""Separate assisted-restart diagnostic. Supplied rewrites use the answer key.

The guide sees only the current request. The simulated writer may restate
one scope, count declaration or mesh at a time. Never rewrite a dimension,
control or a clause with settled evidence. Do not mix with unaided scores.
"""

import json
import re
import sys
from collections import Counter

from formacad.eval import fcl_mesh_review as bench
from formacad.fcl import mesh_review, restatement
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.ground import segment
from formacad.fcl.spec import Design, require
from formacad.fcl.transmission import ROLES


def _rewrite(row, hint):
    span = hint["clause"]
    index = span["index"]
    text = row["text"]
    require(vars(segment(text)[index - 1]) == span)
    refs = row["refs"]
    require(not any(i == index for key, i in refs.items() if key not in ROLES))
    if hint["kind"] == "scope":
        require(index != row["relation"] and index not in refs.values())
        require(re.search(r"\btransmission\b", span["quote"], re.I))
        revised = "Single-stage keyed transmission"
    elif hint["kind"] == "declaration":
        (role,) = [k for k in ROLES if refs[k] == index]
        count = dict(Design.parse(row["line"]).items)[role]
        name = row["names"][ROLES.index(role)]
        require(all(re.search(rf"\b{re.escape(s)}\b", span["quote"]) for s in (name, count)))
        revised = f"Gear {name} has {count} teeth"
    else:
        require(hint["kind"] == "relationship" and index == row["relation"])
        a, b = sorted(row["names"])
        revised = f"{a} and {b} mesh"
    new = text[: span["start"]] + revised + text[span["end"] :]
    require(new != text and len(segment(new)) == len(segment(text)))
    return row | dict(text=new)


def _attempt(row, reader=mesh_review):
    stats = Counter(requests=1, rewrites=0, baseline=0, complete=0, failed=0, changed=0)
    used = set()
    try:
        view = reader.review(row["text"], two_gears=True)
        for _ in range(3):
            hint = restatement._hint(row["text"], view)
            if not hint or len(used) == 2:
                break
            i = hint["clause"]["index"]
            require(i not in used)
            used.add(i)
            row = _rewrite(row, hint)
            stats["rewrites"] += 1
            stats[hint["kind"]] += 1
            before = bench._checked(view)[1]
            view = reader.review(row["text"], two_gears=True)
            after = bench._checked(view)[1]
            if any(after.get(k) != claim for k, claim in before.items()):
                stats["changed"] += 1
                return stats
        if not view["question"]:
            return stats
        branches = bench.previous._branches({k: v for k, v in row.items() if k != "relation"})
        results = [bench._path(reader, row, b) for b in branches]
        if all(r["exact"] for r in results):
            stats["complete"] = 1
            stats["baseline"] = int(not used)
            stats["completed_rewrites"] = len(used)
            stats["reply_paths"] = len(results)
            stats["questions"] = sum(r["questions"] for r in results)
    except FAIL + (RuntimeError,):
        stats["failed"] = 1
    return stats


def score(lines):
    rows = list(lines)
    require(rows and all(type(line) is str and 0 < len(line) <= 65536 for line in rows))
    seen = set()
    totals = Counter()
    for line in rows:
        row = json.loads(line, object_pairs_hook=unique)
        require(type(row) is dict and type(row["text"]) is str and row["text"] not in seen)
        seen.add(row["text"])
        spans = segment(row["text"])
        if set(row) == {"text", "group"}:
            totals["controls"] += 1
            try:
                hint = restatement.guide(row["text"], two_gears=True)
                totals["control_hints"] += int(bool(hint))
                require(
                    not hint
                    or (
                        not hint["approved"]
                        and hint["action"] == "revise_request"
                        and "token" not in hint
                        and "options" not in hint
                    )
                )
            except FAIL + (RuntimeError,):
                totals["control_failures"] += 1
            continue
        list(bench.previous._branches({k: v for k, v in row.items() if k != "relation"}))
        i = row["relation"]
        require(type(i) is int and 1 <= i <= len(spans) and i not in row["refs"].values())
        totals.update(_attempt(row))
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid restatement benchmark. No partial score published.")
