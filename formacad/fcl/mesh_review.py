"""FCL/0.35. Ask about one cited mesh before asking who drives it.

This fallback needs a caller-confirmed two-gear boundary and an explicit
reply that confirms both participants and the *entire* sentence. No text
is removed from the worksheet. No reply is an approval to execute CAD.
"""

import copy
import json
import secrets

from . import conversation, pair_evidence, partial
from . import relation_review as previous
from .decision import FAIL
from .spec import digest, require
from .transmission import FAMILY, ROLES


def _question(plan):
    choice = plan.choices[0]
    evidence = pair_evidence.evidence(plan)
    a, b = evidence["participants"]
    i = choice.relation
    return dict(
        field="mesh",
        kind="evidence",
        unit="clause",
        sentence=i,
        support=choice.support,
        affected=list(ROLES),
        prompt=(
            f"Does sentence {i} concern only the mesh between "
            f"{a['component']} ({a['count']} teeth) and {b['component']} ({b['count']} teeth), "
            "leaving the driver undecided? If it sets a direction or adds any other "
            "requirement, choose revise."
        ),
        **evidence,
    )


def _initial(text, prior):
    plan = pair_evidence.plan(text, prior)
    view = previous._show(plan, (), None, partial._present(plan, ()))
    require((view["question"] or {}).get("kind") == "relationship")
    require(not view["warnings"] and set(ROLES) <= set(view["open_fields"]))
    # The candidate is never allowed to erase, change or detach evidence.
    partial._stable(partial._render(prior, ()), view, ())
    view["question"] = _question(plan)
    return plan, view


def _after(view, evidence):
    """The evidence turn does not fill a CAD field or consume a driver slot."""
    out = copy.deepcopy(view)
    out["mesh_confirmation"] = copy.deepcopy(evidence)
    out["revision"] = digest(json.dumps([view["revision"], evidence], sort_keys=True))
    for row in [*out["fields"], *out.get("confirmations", ())]:
        if "turn" in row:
            row["turn"] += 1
    if "confirmation" in out:
        out["confirmation"] = out["confirmations"][-1].copy()
    if proof := out.get("component_proof"):
        proof["turn"] = 3
        proof["mesh_turn"] = 2
    elif (q := out["question"]) and q["kind"] == "relationship":
        q["prompt"] = q["prompt"].split(" Your answer will replace")[0]
    return out


class Session(previous.Session):
    """A one-use answer confirms one clause or stops the review for revision."""

    def __init__(self, *, two_gears=False):
        super().__init__(two_gears=two_gears)
        self._confirm = self._accepted = None

    def start(self, text, proposals=None):
        self._confirm = self._accepted = self._pending = self._proof = self._completed = None
        if not self._two_gears or conversation._family(text) != FAMILY:
            return copy.deepcopy(super().start(text, proposals))
        plan, self._proof = previous._resolve(text, proposals, True)
        view = self._publish(plan, (), partial._present(plan, ()))
        if not (view["question"] or self._proof) and set(ROLES) <= set(view["open_fields"]):
            try:
                pending, preview = _initial(text, plan)
                preview["question"]["token"] = secrets.token_urlsafe(24)
                self._confirm = pending, preview
                return copy.deepcopy(preview)
            except FAIL:
                pass
        return copy.deepcopy(view)

    def reply(self, answer):
        if self._confirm is None:
            if self._accepted is None:
                return copy.deepcopy(super().reply(answer))
            # The frozen underlying worksheet counts dimension and role
            # answers only. Check the public revision before translation.
            _, _, private = self._pending or (None, None, None)
            require(private is not None)
            if (
                type(answer) is not dict
                or answer.get("revision") != _after(private, self._accepted)["revision"]
            ):
                self._pending = None
                raise ValueError("stale worksheet")
            updated = super().reply(answer | {"revision": private["revision"]})
            return _after(updated, self._accepted)

        (plan, before), self._confirm = self._confirm, None
        q = before["question"]
        require(type(answer) is dict and answer.keys() == {"revision", "token", "field", "value"})
        require(answer["revision"] == before["revision"] and answer["token"] == q["token"])
        require(answer["field"] == "mesh")
        value = answer["value"]
        if value == "revise":
            before["question"] = None
            before["warnings"].append(
                dict(sentence=q["sentence"], reason="Restate the relationship and any constraints.")
            )
            return copy.deepcopy(before)
        require(type(value) is dict and value.keys() == {"sentence", "participants", "meaning"})
        require(type(value["sentence"]) is int and value["sentence"] == q["sentence"])
        require(value["meaning"] == "mesh_only")
        names = sorted(m["component"] for m in q["participants"])
        require(type(value["participants"]) is list and len(value["participants"]) == 2)
        require(
            all(type(n) is str for n in value["participants"])
            and sorted(value["participants"]) == names
        )
        self._accepted = dict(
            turn=2, source="reply", meaning="mesh_only", **pair_evidence.evidence(plan)
        )
        return _after(self._publish(plan, (), partial._present(plan, ())), self._accepted)


def review(text, proposals=None, *, two_gears=False):
    """Stateless preview. Use Session to receive a usable reply token."""
    view = Session(two_gears=two_gears).start(text, proposals)
    if view["question"]:
        view["question"].pop("token", None)
    return view
