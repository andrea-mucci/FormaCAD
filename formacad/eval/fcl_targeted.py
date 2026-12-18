"""Private FCL/0.35 rows in, aggregates out. No models or CAD execution.

Replay both directions and every convention. Labels are visible only to
the simulated respondent and the scorer, never to the session. A hold,
an exception or an unanswerable question never earns completion credit.
"""

import json
import sys
from collections import Counter
from fractions import Fraction

from formacad.eval import fcl_clause_map, fcl_map_search, fcl_mesh_review, fcl_restatement
from formacad.eval import fcl_relation_review as dialogue
from formacad.eval.fcl_conversation import _answer, _checked, _revision
from formacad.fcl import map_review, relation_review, targeted_review
from formacad.fcl.console import unique
from formacad.fcl.decision import FAIL
from formacad.fcl.evidence_check import decimal
from formacad.fcl.followup import _rows
from formacad.fcl.geometry import inspect_design
from formacad.fcl.ground import segment
from formacad.fcl.spec import FIELDS, Design, require
from formacad.fcl.transmission import FAMILY, ROLES

ARMS = ("bounded", "structure", "targeted")


class Bounded(targeted_review.Session):
    """0.36 search and binder, using the same evidence dialogue as both new arms."""

    def _guard(self, text, before):
        # Original comparison has no new fit-scope guard.
        pass

    def _plan(self, text, before):
        prior, proof = relation_review._resolve(text, None, True)
        require(not proof)
        spans = segment(text)
        claim, plan = map_review._bind(spans, text, prior, *fcl_map_search.locate(spans))
        return plan, targeted_review._worksheet(text, before, claim, plan), []


def _reader(arm):
    if arm == "bounded":
        return Bounded(two_gears=True)
    require(arm in ARMS)
    return targeted_review.Session(two_gears=True, clarify=arm == "targeted")


def _application(q, row, values, fields):
    field = q["field"]
    index = row["refs"][field]
    require(index and field not in ROLES and field not in fields)
    require(q["unit"] == "mm" and q["sentence"] == index)
    require(q["clause"] == vars(segment(row["text"])[index - 1]))
    require(q["options"] == ["both_fits" if field == "gap" else "apply", "revise"])
    if field == "gap" and row.get("ambiguous"):
        require(q["basis"] == "unspecified")
        require(q["amount"] == dict(Design.parse(row["line"]).items)["gap"])
    elif field == "gap":
        require(q["basis"] in ("total", "per_side"))
        factor = 2 if q["basis"] == "per_side" else 1
        require(Fraction(q["amount"]) * factor == Fraction(values["gap"]))
    else:
        require(q["basis"] == "nominal" and q["amount"] == values[field])


def _measurement(q, row, key, answer):
    require(q["field"] == key and q["unit"] == "mm")
    if answer in ("total", "per_side"):
        total = dict(Design.parse(row["line"]).items)["gap"]
        require(q["kind"] == "convention" and q["sentence"] == row["refs"][key])
        require(
            q["options"]
            == [
                dict(convention="total", gap=total),
                dict(convention="per_side", gap=decimal(2 * Fraction(total))),
            ]
        )
    else:
        require(q["kind"] == "measurement" and q["sentence"] == 0)


def _path(arm, row, target, branch):
    name, design, refs, key, answer = branch
    (other,) = set(row["names"]) - {name}
    names = dict(driver=name, driven=other)
    values = dict(design.items)
    hidden = design.impact([key]) if key else set()
    counts = Counter(
        paths=1,
        exact=0,
        changed=0,
        wrong_fields=0,
        premature=0,
        questions=0,
        successful_questions=0,
        failures=0,
        invalid_questions=0,
        applications=0,
        confirmations=0,
        preserved=0,
        original_dimensions=0,
    )
    revisions, applications = set(), []
    driver_turn = measure_turn = mesh_turn = 0
    confirmation = None
    responding = False
    try:
        session = _reader(arm)
        view = session.start(row["text"])
        for turn in range(1, 7):
            _revision(view, revisions)
            revisions.add(view["revision"])
            family, fields = _checked(view)
            require(family == FAMILY)
            missing = (set() if driver_turn else set(ROLES)) | (set() if measure_turn else hidden)
            expected = {k: (v, refs[k]) for k, v in values.items() if k not in missing}
            counts["wrong_fields"] += sum(expected.get(k) != val for k, val in fields.items())
            counts["premature"] += len(fields.keys() & missing)
            if turn == 1:
                initial = {k: r for k, r in _rows(view).items() if k in fields and k not in ROLES}
                counts["original_dimensions"] = len(initial)
            require(view.get("applications", []) == applications)
            if confirmation:
                receipt = view["mesh_confirmation"]
                require(receipt["turn"] == mesh_turn and receipt["meaning"] == "mesh_only")
                for k in ("participants", "clause", "map", "map_revision"):
                    if k in confirmation:
                        require(confirmation[k] == receipt[k])
            if not driver_turn:
                require("component_proof" not in view)
            else:
                proof = view["component_proof"]
                require(proof["sources"] == ["reply"] and proof["turn"] == driver_turn)
                require(proof["clarified_sentence"] == row["relation"] and not proof["flow"])
                if mesh_turn:
                    require(proof["mesh_turn"] == mesh_turn)
                for role in ROLES:
                    require(_rows(view)[role]["turn"] == driver_turn)
                    fcl_mesh_review._proof(row, proof[role], names[role], values[role], refs[role])
            if measure_turn:
                require(_rows(view)[key]["turn"] == measure_turn)
            q = view["question"]
            if not q:
                break
            counts["questions"] += 1
            responding = True
            require(turn <= 5)
            if q["kind"] == "application":
                require(not mesh_turn and not driver_turn and len(applications) < 2)
                require(all(a["field"] != q["field"] for a in applications))
                _application(q, row, values, fields)
                value = q["options"][0]
                applications.append(
                    {k: v for k, v in q.items() if k != "token"}
                    | dict(turn=turn + 1, source="reply", value=value)
                )
                counts["applications"] += 1
            elif q["kind"] == "evidence":
                require(not mesh_turn and not driver_turn)
                value = fcl_mesh_review._confirm(q, row, names, values, refs)
                if "map" in q:
                    fcl_clause_map._check_prompt(q, row["text"], target, {"local"})
                    value["confirm_map"] = q["map_revision"]
                mesh_turn, confirmation = turn + 1, q
                counts["confirmations"] += 1
            elif not driver_turn:
                require(q["kind"] == "relationship" and row["relation"] in q["support"])
                value = dialogue._driver(view, row, name, values, refs)
                driver_turn = turn + 1
            else:
                require(key and not measure_turn)
                _measurement(q, row, key, answer)
                value, measure_turn = answer, turn + 1
            responding = False
            before = {k: r for k, r in _rows(view).items() if k in fields}
            view = session.reply(_answer(view, q["field"], value))
            after = _rows(view)
            counts["changed"] += sum(after.get(k) != claim for k, claim in before.items())
        counts["preserved"] = sum(_rows(view).get(k) == r for k, r in initial.items())
        if (
            missing
            or fields != expected
            or any(
                view[k]
                for k in ("open_fields", "unresolved_sentences", "waiting", "question", "warnings")
            )
        ):
            return counts, None
        require(not any(counts[k] for k in ("wrong_fields", "changed", "premature")))
        result = Design(FAMILY, tuple((k, fields[k][0]) for k in FIELDS[FAMILY]))
        inspect_design(result)
        require(result.line == design.line)
        for position, who in ((1, other), (2, name)):
            require(
                session.stage(position)
                == dict(
                    gears={names[k]: int(values[k]) for k in ROLES},
                    intermediate=who,
                    dimensions={k: v for k, v in values.items() if k not in ROLES},
                )
            )
        counts.update(exact=1, successful_questions=counts["questions"])
        return counts, result.line
    except FAIL + (RuntimeError,):
        counts["failures"] = 1
        counts["invalid_questions"] = int(responding)
        return counts, None


def _control(arm, row):
    try:
        view = _reader(arm).start(row["text"])
        _, fields = _checked(view)
        released = bool(fields.keys() & set(ROLES) or view.get("component_proof"))
        asked = bool(view["question"])
        return Counter(
            controls=1,
            held=int(not (released or asked)),
            leaked=int(released),
            unsafe_question=int(asked),
        )
    except FAIL + (RuntimeError,):
        return Counter(controls=1, control_failures=1)


def evaluate(row):
    """Return counts and local program receipts separately. Never print receipts."""
    require(type(row) is dict and type(row["text"]) is str)
    segment(row["text"])
    if set(row) == {"text", "group"}:
        require(type(row["group"]) is str and row["group"])
        return {arm: _control(arm, row) for arm in ARMS}, {}
    paths = list(dialogue._branches({k: v for k, v in row.items() if k != "relation"}))
    key = fcl_clause_map._reference(row)
    require(len(segment(row["text"])) in (9, 10))
    kind = "fit" if row.get("ambiguous") else "missing" if 0 in key.dimensions else "driver"
    totals, receipts = {}, {}
    for arm in ARMS:
        counts = totals[arm] = Counter(requests=1)
        receipts[arm] = []
        for branch in paths:
            result, program = _path(arm, row, key, branch)
            counts.update(result)
            receipts[arm].append(program)
        counts["complete"] = int(all(receipts[arm]))
        counts["unanswered"] = int(not counts["questions"])
        counts["with_application"] = int(bool(counts["applications"]))
        counts[kind + "_requests"] = 1
        counts[kind + "_complete"] = counts["complete"]
        if arm != "bounded":
            delta = counts["complete"] - totals["bounded"]["complete"]
            counts.update(gains=int(delta > 0), losses=int(delta < 0))
    totals["rewrites"] = fcl_restatement._attempt(row)
    return totals, receipts


def score(lines):
    seen = set()
    totals = {arm: Counter() for arm in (*ARMS, "rewrites")}
    for raw in lines:
        require(type(raw) is str and 0 < len(raw) <= 65536)
        row = json.loads(raw, object_pairs_hook=unique)
        counts, _ = evaluate(row)
        require(row["text"] not in seen)
        seen.add(row["text"])
        for arm, metrics in counts.items():
            totals[arm].update(metrics)
    require(seen)
    return totals


if __name__ == "__main__":
    try:
        print(json.dumps(score(sys.stdin), sort_keys=True))
    except FAIL:
        sys.exit("Invalid targeted review benchmark. No partial score published.")
