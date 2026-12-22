"""Local, opt-in measurement review for one caller-confirmed gear pair.

Any outstanding scope question can be answered first. A reply is specific
to one field and revision. Rejection holds the stage but does not erase
independent evidence or prevent reviewing the remaining questions.
"""

import copy
import json
import re
import secrets

from . import conversation, metric_review, partial, relation_review
from . import scope_ledger as ledger
from . import targeted_review
from .decision import FAIL
from .ground import segment
from .spec import digest, require
from .transmission import FAMILY, ROLES


class Session(metric_review.Session):
    def _reset(self):
        super()._reset()
        self._ledger = None
        self._rejected = set()

    def start(self, text):
        self._reset()
        if conversation._family(text) != FAMILY:
            return super().start(text)
        spans = segment(text)
        before = self._inner.start(text)
        # "in" can denote inches. The legacy application screen also
        # accepts it as a preposition, so veto before any metric fallback.
        if re.search(r"\d\s*in\b", text, re.I):
            return self._hold(before, "Supply the dimension explicitly in metric units.")
        try:
            single = ledger.interfaces(spans)
        except FAIL:
            return self._hold(before)
        if not self._closed:
            return self._hold(before) if single else self._publish(before)
        if not single and (before["question"] or before.get("component_proof")):
            return self._publish(before)
        try:
            require(not before.get("component_proof") and set(ROLES) <= set(before["open_fields"]))
            prior, proof = relation_review._resolve(text, None, True)
            require(self._clarify and not proof)
            book, plan, view = ledger.prepare(text, spans, before, prior, single)
        except FAIL:
            if single:
                return self._hold(before)
            # Preserve the frozen reader for requests outside the new protocol.
            return super().start(text)
        self._ledger = book
        self._inner._confirm = plan, view
        self._inner._map = view["question"]["map"]
        self._questions = [req.question(spans) for req in book.requirements.values()]
        return self._publish(view)

    def _hold(self, before, reason="Restate both fits, their conventions and the pair scope."):
        # A previously shown total is no proof of ownership by both fits.
        self._reset()
        held = ledger.withhold(before, {"gap", *ROLES})
        held.pop("component_proof", None)
        # Preserve evidence that an earlier reader exposed, without implying
        # its default joint owner or a usable value for a dependent.
        held["unbound"] = [
            dict(
                field=r["field"],
                term=r["assignment"]["term"],
                unit=r["unit"],
                basis=r["assignment"]["basis"],
                clause=copy.deepcopy(before["sentences"][r["sentence"] - 1]),
            )
            for r in before["fields"]
            if "assignment" in r and r["field"] not in ROLES and r["field"] in held["open_fields"]
        ]
        held["question"] = None
        held["warnings"].append(dict(sentence=0, reason=reason))
        return self._publish(held)

    def _publish(self, view):
        if not self._ledger:
            return super()._publish(view)
        self._private = view
        public = targeted_review._with_replies(view, self._replies)
        public["measurements"] = list(self._ledger.entries(self._replies))
        if self._questions or self._rejected:
            pending = self._rejected | {q["field"] for q in self._questions}
            public = ledger.withhold(public, pending)
            unresolved = set(public["unresolved_sentences"])
            for field in sorted(pending):
                index = self._ledger.facts[field].sentence
                unresolved.add(index)
                if field in self._rejected:
                    public["warnings"].append(
                        dict(sentence=index, reason=f"Revise {field} before exporting this stage.")
                    )
            public["unresolved_sentences"] = sorted(unresolved)
            public["independent"] = [
                dict(q, token=secrets.token_urlsafe(24)) for q in self._questions
            ]
            public["question"] = next(iter(public["independent"]), None)
        public["revision"] = digest(
            json.dumps([public["revision"], public["measurements"]], sort_keys=True)
        )
        self._issued = public
        return copy.deepcopy(public)

    def reply(self, answer):
        if not self._ledger or not (self._questions or self._rejected):
            return super().reply(answer)
        before, self._issued = self._issued, None
        try:
            require(before and type(answer) is dict)
            require(all(type(k) is str and type(v) is str for k, v in answer.items()))
            require(answer.keys() == {"revision", "token", "field", "value"})
            require(answer["revision"] == before["revision"])
            (i,) = [i for i, q in enumerate(before["independent"]) if q["field"] == answer["field"]]
            q = before["independent"][i]
            value = answer["value"]
            require(answer["token"] == q["token"] and value in q["options"])
            step = self._questions.pop(i)
            self._replies.append(
                dict(step, source="reply", turn=len(self._replies) + 2, value=value)
            )
            if value in ("revise", "different_fits"):
                self._rejected.add(q["field"])
            updated = self._publish(self._private)
            partial._stable(before, updated, ())
            return updated
        except FAIL:
            self._reset()
            raise

    def stage(self, position):
        require(not self._rejected)
        return super().stage(position)


def review(text, **options):
    view = Session(**options).start(text)
    for question in [view["question"], *view.get("independent", ())]:
        if question:
            question.pop("token", None)
    return view
