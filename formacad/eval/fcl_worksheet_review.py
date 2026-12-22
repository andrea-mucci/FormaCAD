"""Paired FCL/0.39 and 0.40, with separate accounting for unbound evidence."""

import copy
import json
import sys
from collections import Counter

from formacad.eval import fcl_clause_map, fcl_relation_review
from formacad.eval import fcl_restatement_review as previous
from formacad.eval import fcl_scope_review as dialogue
from formacad.eval.fcl_conversation import _answer, _checked
from formacad.fcl import clause_map, restatement_review, worksheet_review
from formacad.fcl.console import unique
from formacad.fcl.ground import segment
from formacad.fcl.spec import Design, require
from formacad.fcl.transmission import ROLES

READERS = {"0.39": restatement_review.Session, "0.40": worksheet_review.Session}


def _sheet(view, row, target, counts):
    sheet = view.get("worksheet")
    if not sheet:
        return
    spans = segment(row["text"])
    terms = []
    issues = 0
    for item, span in zip(sheet, spans, strict=True):
        require(item["clause"] == vars(span))
        if item["issue"]:
            require(item["issue"] in ("unread", "conflict") and not view["question"])
            require(set(item) == {"issue", "clause"})
            issues += 1
        if entry := item.get("measurement"):
            require(entry["clause"] == vars(span))
            terms.append(entry)
        if "statement" in item:
            previous._statement(
                dict(
                    kind="restatement",
                    sentence=span.index,
                    field=f"sentence_{span.index}",
                    target=item["kind"],
                    clause=item["clause"],
                    statement=item["statement"],
                ),
                row,
                target,
            )
    cited = dialogue._terms({"measurements": terms}, row)
    _, applied = _checked(view)
    require(set(cited) <= set(clause_map.AXES))
    counts.update(
        worksheets=1,
        cited=len(cited),
        supplied=sum(bool(i) for i in target.dimensions),
        outside_assignments=len(cited.keys() - applied.keys()),
        outside_assignments_and_unbound=len(
            cited.keys() - applied.keys() - {d["field"] for d in view.get("unbound", [])}
        ),
        issues=issues,
        multiple_issues=int(issues > 1),
        stalled_sheets=int(not view["question"]),
        stalled_terms=len(cited) if not view["question"] else 0,
    )


def _refusal(start, view, question, row, target, counts):
    """Refuse one clause, then finish the independent ones. Never issue a stage."""
    value = previous._statement(question, row, target)
    request = _answer(view | {"question": question}, question["field"], "revise")
    corrupt = copy.deepcopy(start)
    try:
        corrupt.reply(request | {"value": value | {next(iter(value)): "changed"}})
    except ValueError:
        dialogue._closed(corrupt)
        counts["changes_rejected"] += 1
    else:
        raise ValueError("altered statement")
    refused = copy.deepcopy(start)
    left = {q["field"] for q in view["restatement_questions"]} - {question["field"]}
    while True:
        held = refused.reply(request)
        dialogue._closed(refused)
        dialogue._safe(held)
        require(held["declined"] == [question["sentence"]] and held["warnings"])
        require(held["fields"] == view["fields"] and not held.get("component_proof"))
        require(held.get("worksheet") == view.get("worksheet"))
        require(not held.get("measurements") and not held.get("independent"))
        require({q["field"] for q in held.get("restatement_questions", [])} == left)
        if not left:
            require(not held["question"])
            break
        q = held["question"]
        left.remove(q["field"])
        request = _answer(held, q["field"], previous._statement(q, row, target))
        counts["continued_after_refusal"] += 1
    counts["refusals_held"] += 1


def _prefix(start, row, target, counts):
    session, initial = copy.deepcopy(start)
    view = initial
    remaining = {q["field"] for q in view.get("restatement_questions", [])}
    if not remaining:
        return session, view
    receipts = []
    while remaining:
        q = view["question"]
        dialogue._safe(view)
        require({item["field"] for item in view["restatement_questions"]} == remaining)
        require(view["fields"] == initial["fields"] and not view.get("measurements"))
        _refusal(session, view, q, row, target, counts)
        statement = previous._statement(q, row, target)
        counts["checked_" + q["target"]] += 1
        before = view["revision"]
        view = session.reply(_answer(view, q["field"], statement))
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
        require(view["revision"] != before and view.get("worksheet") == initial.get("worksheet"))
        require(view["restatements"] == receipts)
        previous._unchanged(initial, view)
        dialogue._closed(session)
    require(view["question"] and not view.get("restatement_questions"))
    continuation = previous._Continuation(session, receipts)
    return continuation, continuation.relative(view)


def _run(row, target, branches):
    counts, programs = Counter(), []
    requested = len(branches)
    if not target:
        return previous._run(worksheet_review.Session, row, target, branches)
    kind = "fit" if row.get("ambiguous") else "missing" if 0 in target.dimensions else "driver"
    counts.update(requests=1)
    counts[kind + "_requests"] = 1
    try:
        session = worksheet_review.Session(two_gears=True)
        view = session.start(row["text"])
        dialogue._closed(session)
        _, fields = _checked(view)
        require(set(ROLES).isdisjoint(fields))
        design = Design.parse(row["line"])
        values = dict(design.items)
        require(all(v == (values[k], row["refs"][k]) for k, v in fields.items()))
        if dialogue._scope(view, row):
            require(design.impact(["gap"]).isdisjoint(fields))
        _sheet(view, row, target, counts)
        n = len(view.get("restatement_questions", []))
        counts.update(
            initial_dimensions=len(fields),
            restatements=n,
            offered=int(n > 0),
            unanswered=int(not view["question"]),
        )
        original = session, view
        start = _prefix(original, row, target, counts)
        dialogue._probes(*start, row, counts)
        reverse = None
        if n > 1 or len(start[1].get("independent", [])) > 1:
            reverse = previous._prefix(original, row, target, Counter(), True)
    except dialogue.ERRORS:
        counts.update(failures=1, paths=requested)
        return counts, [None] * requested
    for branch in branches:
        counts["questions"] += n
        line = None
        try:
            line = dialogue._path(start, row, target, branch, counts)
            if line:
                counts["successful_questions"] += n
        except dialogue.ERRORS:
            counts["failures"] += 1
        programs.append(line)
        if reverse:
            counts["reverse_tests"] += 1
            try:
                other = dialogue._path(reverse, row, target, branch, Counter(), True)
                counts["reverse_exact"] += int(bool(line) and line == other)
            except dialogue.ERRORS:
                counts["reverse_failures"] += 1
    counts["first_after_prefix"] = counts.pop("first_reply", 0)
    counts["dimension_after_prefix"] = counts.pop("new_dimension", 0)
    counts["complete"] = int(all(programs))
    counts[kind + "_complete"] = counts["complete"]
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
    old, first = previous._run(restatement_review.Session, row, target, branches)
    new, last = _run(row, target, branches)
    if target:
        delta = new["complete"] - old["complete"]
        new.update(gains=int(delta > 0), losses=int(delta < 0))
    return {"0.39": old, "0.40": new}, {"0.39": first, "0.40": last}


def probe_edits(row):
    """Controlled source restoration, scored separately from interpretation.

    Replace a mesh and one supplied length with explicit unresolved notes.
    Simulate the writer restoring those exact quotes in either order. The
    original quotes are author inputs and earn no design completion credit.
    """
    target = fcl_clause_map._reference(row)
    i = next(row["refs"][k] for k in ("key", "shaft") if row["refs"][k])
    j = target.mesh
    original = segment(row["text"])
    masked = row["text"]
    pending = {i: "Dimension awaiting specification", j: "Contact arrangement awaiting review"}
    for index in sorted(pending, reverse=True):
        span = original[index - 1]
        masked = masked[: span.start] + pending[index] + masked[span.end :]
    counts = Counter(edit_requests=1, edit_orders=2)
    try:
        initial = worksheet_review.Session(two_gears=True)
        blocked = initial.start(masked)
        dialogue._closed(initial)
        require(not blocked["question"] and not blocked.get("component_proof"))
        issues = {r["clause"]["index"] for r in blocked["worksheet"] if r["issue"]}
        require(issues >= pending.keys())
        counts["located_both"] += 1
        counts["only_two_flagged"] += int(issues == pending.keys())
        expected = worksheet_review.review(row["text"], two_gears=True)
    except dialogue.ERRORS:
        counts["initial_edit_failures"] += 1
        return counts
    for first, last in ((i, j), (j, i)):
        session = copy.deepcopy(initial)
        view = blocked
        try:
            for index in (first, last):
                view = session.revise_clause(
                    revision=view["revision"],
                    sentence=index,
                    quote=pending[index],
                    replacement=original[index - 1].quote,
                )
                dialogue._closed(session)
                if index == first:
                    require(not view["question"] and not view.get("component_proof"))
                    require(view["worksheet"][last - 1]["issue"] == "unread")
                    counts["held_after_one_edit"] += 1
            for q in [
                view["question"],
                *view.get("independent", ()),
                *view.get("restatement_questions", ()),
            ]:
                if q:
                    q.pop("token", None)
            # Stalled worksheets also rotate the revision to prevent replay.
            if "worksheet" in expected and not expected["question"]:
                require(view["revision"] != expected["revision"])
                view["revision"] = expected["revision"]
            require(view == expected)
            counts["restored"] += 1
            counts["restored_with_question"] += int(bool(view["question"]))
        except dialogue.ERRORS:
            counts["edit_failures"] += 1
    return counts


def score(lines, *, edits=False):
    totals = {k: Counter() for k in READERS}
    seen = set()
    for line in lines:
        require(type(line) is str and 0 < len(line) <= 65536)
        row = json.loads(line, object_pairs_hook=unique)
        counts, _ = evaluate(row)
        if edits and "refs" in row:
            counts["0.40"].update(probe_edits(row))
        require(row["text"] not in seen)
        seen.add(row["text"])
        for arm, c in counts.items():
            totals[arm].update(c)
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        require(sys.argv[1:] in ([], ["--edits"]))
        print(json.dumps(score(sys.stdin, edits=bool(sys.argv[1:])), sort_keys=True))
    except dialogue.ERRORS:
        sys.exit("Invalid worksheet benchmark. No partial score published.")
