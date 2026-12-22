"""Paired offline FCL/0.38 vs 0.39 review. Print aggregates only.

The respondent knows the intended program. The reader sees only the
request and individual replies. Count exact completion only after all
driver and measurement branches reproduce the full editable program.
"""

import copy
import json
import re
import sys
from collections import Counter

from formacad.eval import fcl_clause_map, fcl_relation_review
from formacad.eval import fcl_scope_review as frozen
from formacad.eval.fcl_conversation import _answer, _checked
from formacad.fcl import restatement_review, scope_review
from formacad.fcl.console import unique
from formacad.fcl.followup import _rows
from formacad.fcl.ground import segment
from formacad.fcl.spec import Design, require
from formacad.fcl.transmission import ROLES

READERS = {"0.38": scope_review.Session, "0.39": restatement_review.Session}


def _statement(q, row, target):
    """Build the response from labels only after checking the exact citation."""
    i = q["sentence"]
    span = segment(row["text"])[i - 1]
    require(q["kind"] == "restatement" and q["field"] == f"sentence_{i}")
    require(q["clause"] == vars(span) and span.index == i)
    if i == target.scope:
        kind, value = "scope", dict(stages="1", gears="2", type="keyed_external_spur")
    elif i == target.mesh:
        a, b = [
            name
            for name in re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", span.quote)
            if name in row["names"]
        ]
        require(a != b)
        kind, value = "mesh", dict(first=a, second=b, relation="mesh_only")
    elif i == row["refs"]["gap"]:
        require(frozen._surface(row) == "shaft_to_bore" and not row.get("ambiguous"))
        amount = dict(Design.parse(row["line"]).items)["gap"]
        kind, value = "bore_fit", dict(surface="shaft_to_bore", total_mm=amount)
    else:
        (member,) = [m for m in target.members if m.sentence == i]
        kind, value = "declaration", dict(component=member.name, teeth=member.count)
    require(q["target"] == kind and q["statement"] == value)
    return value


class _Continuation:
    """Let the frozen dialogue scorer count from the first measurement turn.

    Check every retained receipt, and subtract only the number of already
    scored restatements from reply turns. Source citations never move.
    """

    def __init__(self, session, receipts):
        self.session = session
        self.receipts = receipts

    def relative(self, view):
        require(view["restatements"] == self.receipts)
        rows = [*view.get("applications", ()), *view["fields"], *view.get("confirmations", ())]
        rows.extend(
            view[k] for k in ("confirmation", "mesh_confirmation", "component_proof") if k in view
        )
        for record in rows:
            for field in ("turn", "mesh_turn"):
                if field in record:
                    record[field] -= len(self.receipts)
        return view

    def reply(self, answer):
        return self.relative(self.session.reply(answer))

    def stage(self, i):
        return self.session.stage(i)


def _unchanged(before, view):
    rows = _rows(view)
    require(all(rows[k] == r for k, r in _rows(before).items() if "suggestion" in r))
    require(before["sentences"] == view["sentences"])
    require(not view.get("approved") and not view.get("component_proof"))


def _negative(session, view, q, statement, counts):
    request = _answer(view | {"question": q}, q["field"], "revise")
    refused = copy.deepcopy(session)
    held = refused.reply(request)
    _unchanged(view, held)
    require(held["warnings"] and not held["question"])
    require(held["fields"] == view["fields"] and held["revision"] != view["revision"])
    require(held.get("restatements", []) == view.get("restatements", []))
    require(not any(held.get(k) for k in ("restatement_questions", "measurements", "independent")))
    frozen._safe(held)
    frozen._closed(refused)
    counts["refusals_held"] += 1
    corrupted = copy.deepcopy(session)
    key = next(iter(statement))
    try:
        corrupted.reply(request | {"value": statement | {key: "changed"}})
    except ValueError:
        frozen._closed(corrupted)
        counts["changes_rejected"] += 1
        return
    raise ValueError("altered statement accepted")


def _prefix(start, row, target, counts, reverse=False):
    """Validate the prefix once, then clone its state for each driver path."""
    session, initial = copy.deepcopy(start)
    asks = initial.get("restatement_questions", [])
    if not asks:
        return session, initial
    remaining = {q["field"] for q in asks}
    require(len(remaining) == len(asks))
    view, receipts = initial, []
    values = dict(Design.parse(row["line"]).items)
    refs = row["refs"]
    for _ in asks:
        pending = view["restatement_questions"]
        require({q["field"] for q in pending} == remaining)
        q = pending[-1 if reverse else 0]
        frozen._safe(view)
        require(view["fields"] == initial["fields"])
        require(not view.get("measurements") and not view.get("independent"))
        _, fields = _checked(view)
        require(set(ROLES).isdisjoint(fields))
        require(all(v == (values[k], refs[k]) for k, v in fields.items()))
        if frozen._scope(view, row):
            require(Design.parse(row["line"]).impact(["gap"]).isdisjoint(fields))
        statement = _statement(q, row, target)
        if not reverse:
            _negative(session, view, q, statement, counts)
            counts["checked_" + q["target"]] += 1
        last = view["revision"]
        view = session.reply(_answer(view | {"question": q}, q["field"], statement))
        remaining.remove(q["field"])
        receipts.append(
            dict(
                sentence=q["sentence"],
                clause=q["clause"],
                target=q["target"],
                statement=statement,
                source="reply",
                turn=len(receipts) + 2,
            )
        )
        require(view["revision"] != last and view["restatements"] == receipts)
        _unchanged(initial, view)
        if not reverse and len(receipts) == 1:
            counts["first_restatement_unlocks"] += int(
                bool(_checked(view)[1].keys() - fields.keys())
            )
        frozen._closed(session)
    require(not view.get("restatement_questions") and view["question"])
    continuation = _Continuation(session, receipts)
    return continuation, continuation.relative(view)


def _run(reader, row, target, branches):
    counts, programs = Counter(), []
    try:
        session = reader(two_gears=True)
        view = session.start(row["text"])
        _, fields = _checked(view)
        frozen._closed(session)
    except frozen.ERRORS:
        counts["failures"] += 1
        view = None
    if not target:
        counts.update(
            controls=1,
            held=int(
                view is not None
                and not (
                    set(ROLES).intersection(fields)
                    or view.get("component_proof")
                    or view["question"]
                    or view.get("independent")
                    or view.get("restatement_questions")
                )
            ),
        )
        return counts, programs
    kind = "fit" if row.get("ambiguous") else "missing" if 0 in target.dimensions else "driver"
    counts.update(requests=1, unanswered=int(not view or not view["question"]))
    n = len(view.get("restatement_questions", ())) if view else 0
    counts.update(
        offered=int(n > 0), restatements=n, one_offered=int(n == 1), multi_offered=int(n > 1)
    )
    start = reverse = None
    if view:
        try:
            original = (session, view)
            start = _prefix(original, row, target, counts)
            frozen._probes(*start, row, counts)
        except frozen.ERRORS:
            counts["failures"] += 1
            start = None
    if start and (n > 1 or len(start[1].get("independent", ())) > 1):
        try:
            reverse = _prefix(original, row, target, Counter(), True)
        except frozen.ERRORS:
            counts["reverse_tests"] += len(branches)
            counts["reverse_failures"] += len(branches)
    for branch in branches:
        line = None
        if start is None:
            counts["paths"] += 1
        else:
            counts["questions"] += n
            try:
                line = frozen._path(start, row, target, branch, counts)
                if line:
                    counts["successful_questions"] += n
            except frozen.ERRORS:
                counts["failures"] += 1
        programs.append(line)
        if reverse:
            counts["reverse_tests"] += 1
            try:
                other = frozen._path(reverse, row, target, branch, Counter(), True)
                counts["reverse_exact"] += int(bool(line) and line == other)
            except frozen.ERRORS:
                counts["reverse_failures"] += 1
    # The frozen counters start after any restatement turns. Keep their
    # meaning explicit instead of treating them as the first user action.
    counts["first_after_prefix"] = counts.pop("first_reply", 0)
    counts["dimension_after_prefix"] = counts.pop("new_dimension", 0)
    complete = int(all(programs))
    counts.update(
        complete=complete,
        one_complete=complete * int(n == 1),
        multi_complete=complete * int(n > 1),
        initial_dimensions=len(fields) if view else 0,
        completed_initial_dimensions=len(fields) if complete else 0,
    )
    counts[kind + "_requests"] = 1
    counts[kind + "_complete"] = complete
    return counts, programs


def evaluate(row):
    require(type(row) is dict)
    segment(row["text"])
    if set(row) == {"text", "group"}:
        require(type(row["group"]) is str and row["group"])
        target, branches = None, []
    else:
        if "fit_surface" in row:
            require(row["fit_surface"] in ("shaft_to_bore", "key_to_keyway") and row["refs"]["gap"])
        branches = list(
            fcl_relation_review._branches(
                {k: v for k, v in row.items() if k not in ("relation", "fit_surface")}
            )
        )
        target = fcl_clause_map._reference(row)
    totals, receipts = {}, {}
    for arm, reader in READERS.items():
        totals[arm], receipts[arm] = _run(reader, row, target, branches)
    if target:
        delta = totals["0.39"]["complete"] - totals["0.38"]["complete"]
        totals["0.39"].update(gains=int(delta > 0), losses=int(delta < 0))
    return totals, receipts


def score(lines):
    totals = {arm: Counter() for arm in READERS}
    seen = set()
    for line in lines:
        require(type(line) is str and 0 < len(line) <= 65536)
        row = json.loads(line, object_pairs_hook=unique)
        counts, _ = evaluate(row)
        require(row["text"] not in seen)
        seen.add(row["text"])
        for arm, results in counts.items():
            totals[arm].update(results)
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except frozen.ERRORS:
        sys.exit("Invalid restatement benchmark. No partial score published.")
