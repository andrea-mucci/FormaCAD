"""Paired offline dialogues with refusal and reply-order controls.

Only the original text reaches start(). Simulate a reply only after checking
the question against the independent label. Clone the initial state for each
branch to compare identical starting evidence. Never print labels or receipts.
"""

import copy
import json
import re
import sys
from collections import Counter
from fractions import Fraction

from formacad.eval import fcl_clause_map, fcl_mesh_review
from formacad.eval import fcl_relation_review as dialogue
from formacad.eval import fcl_targeted as previous
from formacad.eval.fcl_conversation import _answer, _checked, _revision
from formacad.fcl import metric_review, scope_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.followup import _rows
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.spec import FIELDS, TERM, Design, require
from formacad.fcl.transmission import FAMILY, ROLES

READERS = {"0.37": metric_review.Session, "0.38": scope_review.Session}
ERRORS = FAIL + (RuntimeError,)


def _closed(session):
    for i in (1, 2):
        try:
            session.stage(i)
        except ValueError:
            continue
        raise ValueError("premature stage")


def _surface(row):
    # Independent panel annotation, never supplied to either reader.
    if "fit_surface" in row:
        return row["fit_surface"]
    i = row["refs"]["gap"]
    if i:
        raw = segment(row["text"])[i - 1].quote.lower()
        bore = bool(re.search(r"\b(?:bores?|shafts?)\b", raw))
        key = bool(re.search(r"\b(?:keyways?|keys?)\b", raw))
        if bore != key:
            return "shaft_to_bore" if bore else "key_to_keyway"


def _scope(view, row):
    field = _surface(row)
    if not field or any(a["value"] == "both_fits" for a in view.get("applications", [])):
        return False
    return True


def _safe(view):
    require(not {"fit_check", "range_mm"}.intersection(view))


def _terms(view, row):
    spans = segment(row["text"])
    terms = {}
    for entry in view.get("measurements", []):
        k = entry["field"]
        require(k not in terms and row["refs"][k])
        require(entry["clause"] == vars(spans[row["refs"][k] - 1]))
        term, basis = entry["term"], entry["basis"]
        expected = dict(Design.parse(row["line"]).items)[k]
        match = TERM.fullmatch(expected)
        require(entry["depends_on"] == (match[1] if match else None))
        require(entry["source_surface"] == (_surface(row) if k == "gap" else None))
        pending_unit = entry["check"] == "unit" and entry["state"] != "confirmed"
        require(entry["unit"] == (None if pending_unit else "mm"))
        if basis == "per_side":
            require(k == "gap" and 2 * Fraction(term) == Fraction(expected))
        else:
            require(term == expected)
        if k == "gap":
            require((basis == "unspecified") == bool(row.get("ambiguous")))
        else:
            require(basis == "nominal")
        terms[k] = (term, basis, entry["clause"], entry["source_surface"], entry["depends_on"])
    return terms


def _check(q, row, values, fields):
    options = q["options"]
    if q.get("check") == "ownership":
        require(options == ["both_fits", "different_fits", "revise"] and q["field"] == "gap")
        require(q["source_surface"] == _surface(row) and _surface(row))
        q = q | {"options": ["both_fits", "revise"]}
    previous._application(q, row, values, fields)


def _decline(initial, view, row, refused, value):
    session = copy.deepcopy(initial)
    offered = len(view["independent"])
    initial_terms = _terms(view, row)
    field = refused["field"]
    while True:
        prompt = view | {"question": refused}
        prior = {k: r for k, r in _rows(view).items() if "suggestion" in r}
        view = session.reply(_answer(prompt, refused["field"], value))
        _closed(session)
        _safe(view)
        _, present = _checked(view)
        require(not view.get("component_proof") and not set(ROLES).intersection(present))
        require(not Design.parse(row["line"]).impact([field]).intersection(present))
        require(_terms(view, row) == initial_terms)
        require(all(_rows(view)[k] == r for k, r in prior.items()))
        require(view["warnings"])
        if not (refused := view["question"]):
            break
        require(refused["kind"] == "application" and refused["field"] != field)
        require(len(view["applications"]) < len(initial_terms))
        _check(refused, row, dict(Design.parse(row["line"]).items), present)
        value = refused["options"][0]
    require(len(view["applications"]) == offered)
    return len(view["applications"]) - 1


def _probes(session, view, row, counts):
    for q in view.get("independent", []):
        for value in q["options"][1:]:
            counts[value + "_tests"] += 1
            try:
                progress = _decline(session, view, row, q, value)
                counts[value + "_held"] += 1
                counts["other_replies_after_refusal"] += progress
            except ERRORS:
                counts["refusal_failures"] += 1


def _proof(view, row, names, values, refs, mesh, driver, measure, key):
    if mesh:
        turn, confirmation = mesh
        receipt = view["mesh_confirmation"]
        require(receipt["turn"] == turn and receipt["meaning"] == "mesh_only")
        for k in ("participants", "clause", "map", "map_revision"):
            if k in confirmation:
                require(receipt[k] == confirmation[k])
    if not driver:
        require("component_proof" not in view)
    else:
        proof = view["component_proof"]
        require(proof["sources"] == ["reply"] and proof["turn"] == driver)
        require(proof["clarified_sentence"] == row["relation"] and not proof["flow"])
        require(not mesh or proof["mesh_turn"] == mesh[0])
        for k in ROLES:
            require(_rows(view)[k]["turn"] == driver)
            fcl_mesh_review._proof(row, proof[k], names[k], values[k], refs[k])
    if measure:
        require(_rows(view)[key]["turn"] == measure)


def _path(start, row, target, branch, counts, reverse=False):
    name, design, refs, key, answer = branch
    (other,) = set(row["names"]) - {name}
    names = dict(driver=name, driven=other)
    values = dict(design.items)
    session, view = copy.deepcopy(start)
    mesh = driver = measure = None
    revisions, applications = set(), []
    counts["paths"] += 1
    original = {k: r for k, r in _rows(view).items() if "suggestion" in r and k not in ROLES}
    counts["original_dimensions"] += len(original)
    terms = _terms(view, row)
    counts["source_terms"] += len(terms)
    for turn in range(1, 11):
        _revision(view, revisions)
        revisions.add(view["revision"])
        family, fields = _checked(view)
        require(family == FAMILY and _terms(view, row) == terms)
        missing = set() if driver else set(ROLES)
        if key and not measure:
            missing.update(design.impact([key]))
        pending = view.get("independent", [])
        if _scope(view, row):
            missing.update(design.impact(["gap"]))
        if pending or _scope(view, row):
            if {"fit_check", "range_mm"}.intersection(view):
                counts["premature_geometry"] += 1
            _safe(view)
        for item in pending:
            missing.update(design.impact([item["field"]]))
        wrong = sum((values.get(k), refs.get(k)) != v for k, v in fields.items())
        counts["wrong_fields"] += wrong
        counts["premature"] += len(missing.intersection(fields))
        require(not wrong)
        if not missing.isdisjoint(fields):
            # Record exposed rows independently, including a stalled baseline.
            _closed(session)
            return
        require(view.get("applications", []) == applications)
        _proof(view, row, names, values, refs, mesh, driver, measure, key)
        q = view["question"]
        if not q:
            break
        _closed(session)
        if pending and reverse:
            q = pending[-1]
        counts["questions"] += 1
        if q["kind"] == "application":
            require(not mesh and not driver and all(a["field"] != q["field"] for a in applications))
            _check(q, row, values, fields)
            value = q["options"][0]
            applications.append(
                {k: v for k, v in q.items() if k != "token"}
                | dict(turn=turn + 1, source="reply", value=value)
            )
            counts["applications"] += 1
        elif q["kind"] == "evidence":
            require(not mesh and not driver)
            value = fcl_mesh_review._confirm(q, row, names, values, refs)
            if "map" in q:
                fcl_clause_map._check_prompt(q, row["text"], target, {"local"})
                value["confirm_map"] = q["map_revision"]
            mesh = turn + 1, q
        elif not driver:
            require(q["kind"] == "relationship" and row["relation"] in q["support"])
            value = dialogue._driver(view, row, name, values, refs)
            driver = turn + 1
        else:
            require(key and not measure)
            previous._measurement(q, row, key, answer)
            value, measure = answer, turn + 1
        prior = {k: _rows(view)[k] for k in fields}
        view = session.reply(_answer(view | {"question": q}, q["field"], value))
        after = _rows(view)
        changed = sum(after[k] != r for k, r in prior.items())
        counts["changed"] += changed
        require(not changed)
        if turn == 1:
            counts["first_reply"] += 1
            counts["new_dimension"] += int(
                any(
                    k not in prior and k not in ROLES and "suggestion" in r
                    for k, r in after.items()
                )
            )
        if pending:
            remaining = {i["field"] for i in view.get("independent", [])}
            require(remaining == {i["field"] for i in pending} - {q["field"]})
            require(
                any(
                    e["field"] == q["field"] and e["state"] == "confirmed"
                    for e in view["measurements"]
                )
            )
            counts["independent_replies"] += 1
    else:
        raise ValueError("too many turns")
    counts["preserved"] += len(original)
    counts["terms_preserved"] += len(terms)
    if (
        missing
        or fields.keys() != values.keys()
        or any(view[k] for k in ("open_fields", "unresolved_sentences", "waiting", "warnings"))
    ):
        _closed(session)
        return
    result = Design(FAMILY, tuple((k, fields[k][0]) for k in FIELDS[FAMILY]))
    inspect_design(result)
    require(result == design)
    for position, who in ((1, other), (2, name)):
        require(
            session.stage(position)
            == dict(
                gears={names[k]: int(values[k]) for k in ROLES},
                intermediate=who,
                dimensions={k: v for k, v in values.items() if k not in ROLES},
            )
        )
    counts.update(exact=1, successful_questions=turn - 1, successful_dimensions=len(original))
    return result.line


def evaluate(row):
    """Emit aggregate metrics and private program receipts, never raw replies."""
    require(type(row) is dict)
    segment(row["text"])
    control = set(row) == {"text", "group"}
    if control:
        require(type(row["group"]) is str and row["group"])
    else:
        if "fit_surface" in row:
            require(row["fit_surface"] in ("shaft_to_bore", "key_to_keyway") and row["refs"]["gap"])
        branches = list(
            dialogue._branches(
                {k: v for k, v in row.items() if k not in ("relation", "fit_surface")}
            )
        )
        target = fcl_clause_map._reference(row)
        kind = "fit" if row.get("ambiguous") else "missing" if 0 in target.dimensions else "driver"
    totals, receipts = {}, {}
    for arm, reader in READERS.items():
        stats = totals[arm] = Counter()
        programs = receipts[arm] = []
        try:
            session = reader(two_gears=True)
            view = session.start(row["text"])
            _, fields = _checked(view)
            _closed(session)
        except ERRORS:
            stats["failures"] += 1
            view = None
        if control:
            stats.update(
                controls=1,
                held=int(
                    view is not None
                    and not (
                        set(ROLES).intersection(fields)
                        or view.get("component_proof")
                        or view["question"]
                        or view.get("independent")
                    )
                ),
            )
            continue
        if view:
            _probes(session, view, row, stats)
        multi = bool(view and len(view.get("independent", [])) > 1)
        stats.update(
            requests=1, multiple=int(multi), unanswered=int(not view or not view["question"])
        )
        for branch in branches:
            if not view:
                stats["paths"] += 1
                programs.append(None)
                continue
            try:
                line = _path((session, view), row, target, branch, stats)
            except ERRORS:
                stats["failures"] += 1
                line = None
            programs.append(line)
            if multi:
                stats["reverse_tests"] += 1
                try:
                    other = _path((session, view), row, target, branch, Counter(), True)
                    stats["reverse_exact"] += int(bool(line) and line == other)
                except ERRORS:
                    stats["reverse_failures"] += 1
        stats["complete"] = int(all(programs))
        stats[kind + "_complete"] = stats["complete"]
        stats[kind + "_requests"] = 1
    if not control:
        delta = totals["0.38"]["complete"] - totals["0.37"]["complete"]
        totals["0.38"].update(gains=int(delta > 0), losses=int(delta < 0))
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
    except ERRORS:
        sys.exit("Invalid scope benchmark. No partial score published.")
