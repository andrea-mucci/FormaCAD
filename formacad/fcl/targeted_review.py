"""One quoted measurement at a time, before confirming a named gear pair.

The original request is immutable. A user can approve an interpretation
of a clause or decline it, never insert a different number through it.
All sessions are read-only and can never approve execution.
"""

import copy
import json
import secrets

from . import clause_recovery, conversation, map_review, mesh_review, partial, relation_review
from .clause_map import AXES
from .decision import FAIL
from .ground import segment
from .spec import digest, require
from .transmission import FAMILY, ROLES


def _prepare(text, before, clarify):
    prior, proof = relation_review._resolve(text, None, True)
    require(not proof)
    claim, plan, questions = clause_recovery.recover(text, prior, before, clarify=clarify)
    return plan, _worksheet(text, before, claim, plan), questions


def _worksheet(text, before, claim, plan):
    view = relation_review._show(plan, (), None, partial._present(plan, ()))
    require((view["question"] or {}).get("kind") == "relationship")
    require(not view["warnings"] and set(ROLES) <= set(view["open_fields"]))
    partial._stable(before, view, ())

    spans = plan.book.spans
    q = mesh_review._question(plan)
    review = dict(
        scope=vars(spans[claim.scope - 1]).copy(),
        declarations=[vars(spans[m.sentence - 1]).copy() for m in claim.members],
        dimensions=dict(zip(AXES, claim.dimensions, strict=True)),
        sources=["local"],
    )
    q.update(
        prompt=(
            "Confirm that the scope and declarations below specify exactly this pair and "
            "these counts, without other requirements. " + q["prompt"]
        ),
        map=review,
        map_support=sorted({claim.scope, *q["support"]}),
        map_revision=digest(
            json.dumps([text, review, q["clause"], q["participants"]], sort_keys=True)
        ),
        token=secrets.token_urlsafe(24),
    )
    view["question"] = q
    return view


def _with_replies(view, replies):
    """Only the public turn numbers change. Original offsets stay fixed."""
    out = copy.deepcopy(view)
    if not replies:
        return out
    out["applications"] = copy.deepcopy(replies)
    out["revision"] = digest(json.dumps([view["revision"], replies], sort_keys=True))
    for item in [*out["fields"], *out.get("confirmations", ())]:
        if "turn" in item:
            item["turn"] += len(replies)
    if "confirmation" in out:
        out["confirmation"] = out["confirmations"][-1].copy()
    if "mesh_confirmation" in out:
        out["mesh_confirmation"]["turn"] += len(replies)
    if proof := out.get("component_proof"):
        proof["turn"] += len(replies)
        if "mesh_turn" in proof:
            proof["mesh_turn"] += len(replies)
    return out


class Session:
    """Advisory, explicit two-gear review. No caller-supplied maps or labels."""

    def __init__(self, *, two_gears=False, clarify=True):
        require(type(two_gears) is bool and type(clarify) is bool)
        self._closed = two_gears
        self._clarify = clarify
        self._reset()

    def _reset(self):
        self._inner = map_review.Session(two_gears=self._closed)
        self._private = self._issued = self._original = None
        self._questions = []
        self._replies = []

    def _plan(self, text, before):
        return _prepare(text, before, self._clarify)

    def _guard(self, text, before):
        required = clause_recovery.fit_questions(segment(text))
        if required:
            require(not before["question"] and not before.get("component_proof"))
            require(
                not any(
                    r.get("sentence") in required and "suggestion" in r for r in before["fields"]
                )
            )

    def start(self, text):
        self._reset()
        before = self._inner.start(text)
        if not self._closed or conversation._family(text) != FAMILY:
            return self._publish(before)
        try:
            self._guard(text, before)
        except FAIL:
            self._reset()
            before["question"] = None
            before["warnings"].append(
                dict(
                    sentence=0, reason="Clarify both fit surfaces and the basis before proceeding."
                )
            )
            return self._publish(before)
        if (
            not before["question"]
            and not before.get("component_proof")
            and set(ROLES) <= set(before["open_fields"])
        ):
            try:
                plan, view, questions = self._plan(text, before)
            except FAIL:
                return self._publish(before)
            # Install only the private, fully preflighted evidence question.
            # The proposed values cannot reach the client until every
            # outstanding application has its own explicit response.
            self._inner._confirm = plan, view
            self._inner._map = view["question"]["map"]
            self._questions = questions
            self._original = before
            return self._publish(view)
        return self._publish(before)

    def _publish(self, view):
        self._private = view
        public = _with_replies(self._original if self._questions else view, self._replies)
        if self._questions:
            q = self._questions[0]
            public["question"] = dict(q, token=secrets.token_urlsafe(24))
            public["revision"] = digest(json.dumps([public["revision"], q], sort_keys=True))
        self._issued = public
        return copy.deepcopy(public)

    def reply(self, answer):
        before, self._issued = self._issued, None
        try:
            require(before and before["question"])
            q = before["question"]
            require(
                type(answer) is dict and answer.keys() == {"revision", "token", "field", "value"}
            )
            require(all(type(k) is str for k in answer))
            require(all(type(answer[k]) is str for k in ("revision", "token", "field")))
            value = answer["value"]
            if q.get("kind") == "evidence" and type(value) is dict:
                require(all(type(k) is str for k in value))
                require(
                    type(value.get("meaning")) is str and type(value.get("confirm_map", "")) is str
                )
            else:
                require(type(value) is str)
            require(answer["revision"] == before["revision"] and answer["token"] == q["token"])
            require(answer["field"] == q["field"])
            if self._questions:
                require(value in q["options"])
                item = self._questions.pop(0)
                self._replies.append(
                    dict(item, value=value, source="reply", turn=len(self._replies) + 2)
                )
                if value == "revise":
                    held = _with_replies(self._original, self._replies)
                    held["warnings"].append(
                        dict(
                            sentence=q["sentence"], reason="Restate this measurement and its scope."
                        )
                    )
                    self._reset()
                    return held
                updated = self._publish(self._private)
            else:
                view = self._inner.reply(answer | {"revision": self._private["revision"]})
                updated = self._publish(view)
            if self._replies:
                partial._stable(before, updated, ())
            return updated
        except FAIL:
            self._reset()
            raise

    def stage(self, position):
        require(self._issued is not None and not self._questions)
        return self._inner.stage(position)


def review(text, **options):
    view = Session(**options).start(text)
    if view["question"]:
        view["question"].pop("token", None)
    return view
