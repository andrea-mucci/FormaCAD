"""One-clause restatements for a stalled, caller-confirmed spur pair.

The user supplies a structured statement about one original sentence.
A restatement never changes a measurement, assigns the driver, extends a
bore measurement to a keyway or authorizes execution.
"""

import copy
import json
import re
import secrets

from . import clause_restatement, conversation, partial, relation_review, scope_ledger, scope_review
from .decision import FAIL
from .ground import segment
from .spec import digest, require
from .transmission import FAMILY, ROLES

_TARGETS = {
    "scope": "one keyed external spur stage with exactly two gears",
    "mesh": "direct engagement of the named gears with no direction specified",
    "declaration": "the tooth count of the named gear",
    "bore_fit": "the total clearance between the gear bore diameter and shaft diameter",
}


def _prompt(change, spans):
    return dict(
        kind="restatement",
        field=f"sentence_{change.index}",
        sentence=change.index,
        clause=vars(spans[change.index - 1]).copy(),
        target=change.kind,
        statement=change.meaning.copy(),
        prompt=(
            f"Does sentence {change.index} specify only {_TARGETS[change.kind]}? "
            "Return the structured statement if it captures the whole requirement. "
            "Choose revise if anything differs or is missing."
        ),
    )


def _attach(view, receipts):
    if not receipts:
        return view
    view = copy.deepcopy(view)
    view["restatements"] = copy.deepcopy(receipts)
    view["revision"] = digest(json.dumps([view["revision"], receipts], sort_keys=True))
    for group in ("applications", "fields", "confirmations"):
        for record in view.get(group, ()):
            if "turn" in record:
                record["turn"] += len(receipts)
    if "confirmation" in view:
        view["confirmation"] = view["confirmations"][-1].copy()
    for key in ("mesh_confirmation", "component_proof"):
        if key in view:
            for field in ("turn", "mesh_turn"):
                if field in view[key]:
                    view[key][field] += len(receipts)
    return view


class Session:
    def __init__(self, *, two_gears=False, clarify=True):
        self._reader = scope_review.Session(two_gears=two_gears, clarify=clarify)
        self._clear()

    def _clear(self):
        self._reader._reset()
        self._initial = self._issued = self._trial = None
        self._pending = []
        self._receipts = []

    def start(self, text):
        self._clear()
        try:
            return self._start(text)
        except Exception:
            self._clear()
            raise

    def _start(self, text):
        before = self._reader.start(text)
        if self._reader._ledger:
            if blocked := clause_restatement.unsupported(self._reader._ledger):
                return self._hold(before, blocked)
        if (
            not self._reader._closed
            or not self._reader._clarify
            or before["question"]
            or before.get("component_proof")
            or conversation._family(text) != FAMILY
            or not set(ROLES) <= set(before["open_fields"])
            or re.search(r"\d\s*in\b", text, re.I)
        ):
            return self._publish(before)
        spans = segment(text)
        try:
            prior, proof = relation_review._resolve(text, None, True)
            require(not proof)
            changes, book, plan, view = clause_restatement.prepare(text, spans, before, prior)
        except FAIL:
            return self._publish(before)
        if blocked := clause_restatement.unsupported(book, changes):
            return self._hold(before, blocked)
        self._initial = before
        self._trial = book, plan, view
        self._pending = [_prompt(change, spans) for change in changes]
        return self._ask()

    def _hold(self, before, blocked):
        view = scope_ledger.withhold(before, {*blocked, *ROLES})
        for key in ("measurements", "independent", "component_proof"):
            view.pop(key, None)
        view["question"] = None
        unresolved = set(view["unresolved_sentences"])
        for i in sorted(set(blocked.values())):
            unresolved.add(i)
            view["warnings"].append(
                dict(
                    sentence=i,
                    reason="Restate this measurement separately from any other requirement.",
                )
            )
        view["unresolved_sentences"] = sorted(unresolved)
        view["revision"] = digest(json.dumps([view["revision"], blocked], sort_keys=True))
        self._clear()
        return view

    def _publish(self, view):
        self._issued = _attach(view, self._receipts)
        return copy.deepcopy(self._issued)

    def _ask(self):
        view = copy.deepcopy(self._initial)
        # Keep the stalled worksheet intact. Even the trial measurement
        # ledger is private until every localized statement is supplied.
        for key in ("range_mm", "fit_check"):
            view.pop(key, None)
        for q in self._pending:
            q["token"] = secrets.token_urlsafe(24)
        view["restatement_questions"] = copy.deepcopy(self._pending)
        view["question"] = view["restatement_questions"][0]
        view["unresolved_sentences"] = sorted(
            set(view["unresolved_sentences"]) | {q["sentence"] for q in self._pending}
        )
        return self._publish(view)

    def _resume(self):
        book, plan, view = self._trial
        self._trial = None
        reader = self._reader
        reader._reset()
        reader._inner.start(plan.original)
        reader._ledger = book
        reader._inner._confirm = plan, view
        reader._inner._map = view["question"]["map"]
        reader._questions = [req.question(book.spans) for req in book.requirements.values()]
        return self._publish(reader._publish(view))

    def _restate(self, answer):
        (q,) = [item for item in self._pending if item["field"] == answer["field"]]
        require(q["token"] == answer["token"])
        value = answer["value"]
        if type(value) is str and value == "revise":
            held = copy.deepcopy(self._issued)
            held.pop("restatement_questions")
            held["revision"] = digest(json.dumps([held["revision"], q["field"], value]))
            held["warnings"].append(
                dict(sentence=q["sentence"], reason="Revise this clause before continuing.")
            )
            held["question"] = None
            self._clear()
            return held
        require(type(value) is dict)
        require(all(type(k) is str and type(v) is str for k, v in value.items()))
        require(value == q["statement"])
        receipt = {k: copy.deepcopy(q[k]) for k in ("sentence", "clause", "target", "statement")}
        self._receipts.append(dict(receipt, source="reply", turn=2 + len(self._receipts)))
        self._pending.remove(q)
        return self._ask() if self._pending else self._resume()

    def reply(self, answer):
        try:
            before = self._issued
            require(before and type(answer) is dict and all(type(k) is str for k in answer))
            require(answer.keys() == {"revision", "field", "token", "value"})
            require(all(type(answer[k]) is str for k in ("revision", "field", "token")))
            require(answer["revision"] == before["revision"])
            if self._pending:
                view = self._restate(answer)
            else:
                inner = answer | {"revision": self._reader._issued["revision"]}
                view = self._publish(self._reader.reply(inner))
            if self._receipts:
                partial._stable(before, view, ())
            return view
        except Exception:
            # Even an unexpected rendering failure must invalidate a
            # downstream stage that the numerical checker just completed.
            self._clear()
            raise

    def stage(self, position):
        require(self._issued and not self._pending and self._trial is None)
        return self._reader.stage(position)


def review(text, **options):
    view = Session(**options).start(text)
    for q in [
        view["question"],
        *view.get("independent", ()),
        *view.get("restatement_questions", ()),
    ]:
        if q:
            q.pop("token", None)
    return view
