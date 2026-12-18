"""Read-only transmission dialogue with independent missing inputs.

A supported reply is either an evidenced choice or one new positive decimal
in millimetres. Citation 0 is reserved for a measurement supplied in a reply.
Neither the preview nor a completed conversation executes a design.
"""

import copy
import json
import secrets
import sys
from dataclasses import dataclass
from itertools import product

from . import assembly_slots, component_refs, conversation, dimensions, followup
from .console import unique
from .decision import FAIL
from .obligations import OWNERS
from .geometry import guidance
from .ground import Reading
from .spec import TERM, literal, require
from .transmission import FAMILY, QUANTITIES

_MEASURES = {
    "module": "module for the gear pair",
    "shaft": "diameter of both shafts",
    "key": "width of both square keys",
    "face": "axial face width of both gears",
    "backlash": "backlash at the mesh",
    "gap": "total clearance across the bore diameter and across the keyway width",
}


@dataclass(frozen=True)
class Measurement:
    field: str
    value: str
    sentence: int = 0

    def record(self):
        return dict(
            owner=OWNERS[FAMILY][self.field],
            quantity=QUANTITIES[self.field],
            unit="mm",
            basis="total" if self.field == "gap" else "nominal",
            term=self.value,
            sentence=0,
            source="reply",
        )


def _collect(text, outputs):
    plan = component_refs.guard(component_refs.collect(text, outputs))
    # "Twice the clearance" could be twice the per-side number. Branching
    # on the fit itself must not decide what an unqualified equation means.
    if any(c.field == "gap" for c in plan.choices):
        for fact in plan.facts:
            if (link := TERM.fullmatch(fact.term)) and link[1] == "gap":
                source = plan.book.spans[fact.sentence - 1]
                if not any(
                    label.lastgroup == "gap" and assembly_slots._TOTAL.search(label[0])
                    for label in assembly_slots._LABELS.finditer(source.quote.lower())
                ):
                    plan.book.block(
                        source, "Specify the clearance basis for this relationship", {fact.field}
                    )
    return plan


def _render(plan, answers):
    view = plan.render(answers)
    view["question"] = None
    # When a single root remains, project every linked expression and
    # inequality onto it. An impossible final input must not get a token.
    absent = [r for r in view["fields"] if "suggestion" not in r]
    if len(absent) == 1 and absent[0]["state"] == "unresolved" and absent[0]["field"] in _MEASURES:
        root = absent[0]["field"]
        claims = tuple(
            (f["field"], f["suggestion"], f["sentence"])
            for f in view["fields"]
            if "suggestion" in f
        )
        try:
            limits = guidance(Reading(FAMILY, tuple(plan.book.spans), claims, root))
            view["range_mm"] = [limits["minimum"], limits["maximum"]]
        except FAIL:
            absent[0]["state"] = "inconsistent"
            view["warnings"].append(
                dict(sentence=0, reason="No feasible nominal value for " + root)
            )

    blocked = []
    # Keep a supported relationship internally but expose no suggestion
    # until its source is known. A dependent is never a missing literal.
    for row in view["fields"]:
        if row["state"] == "equation" and "resolved_mm" not in row:
            blocked.append(
                dict(field=row["field"], source=row["path"][-1], sentence=row["sentence"])
            )
            replacement = dimensions._blank(row, "blocked")
            row.clear()
            row.update(replacement)
    view["open_fields"] = [f["field"] for f in view["fields"] if "suggestion" not in f]
    view["waiting"] = blocked
    return view


def _stable(before, after, groups):
    rows = followup._rows(after)
    for row in before["fields"]:
        if "suggestion" in row:
            require(row == rows[row["field"]])
    for group in groups:
        for fact in group:
            bound = rows[fact.field]
            require(bound.get("suggestion") == fact.value and bound["sentence"] == fact.sentence)
    require(not any(r["state"] in {"inconsistent", "conflict"} for r in rows.values()))


def _affected(plan, key):
    reachable = {key}
    for _ in plan.facts:
        for fact in plan.facts:
            if (m := TERM.fullmatch(fact.term)) and m[1] in reachable:
                reachable.add(fact.field)
    return sorted(reachable - {key})


def _next(plan, answers, view):
    if plan.book.unexplained or dimensions._SCOPE.search(plan.text):
        return
    rows = followup._rows(view)
    if any(r["state"] in {"inconsistent", "conflict", "disputed"} for r in rows.values()):
        return
    pending = plan.choices[len(answers) :]
    if pending:
        # Exercise every *explicit* branch with genuinely absent lengths
        # left absent. Failure never selects the other interpretation.
        for path in product(*(choice.alternatives for choice in pending)):
            _stable(view, _render(plan, answers + path), path)
        choice = pending[0]
        if choice.field == "driver":
            q = choice.question([c.field for c in pending])
            q["support"] = sorted({fact.sentence for fact in choice.alternatives[0]})
            return q
        return choice.question(["gap", *_affected(plan, "gap")])
    # Never ask the user to replace a disputed measurement, an unparsed
    # requirement or a blocked expression with an invented nominal input.
    if not plan.facts and not plan.choices:
        return
    if any(
        reason not in {"Unverified shared dimension", "Unresolved component references"}
        for _, reason in plan.book.warnings
    ):
        return
    possible = [k for k in _MEASURES if rows[k]["state"] == "unresolved"]
    if possible:
        key = max(possible, key=lambda k: len(_affected(plan, k)))
        affected = _affected(plan, key)
        hint = ""
        if limits := view.get("range_mm"):
            hint = f" Current nominal range {limits[0]} to {limits[1]} mm."
        return dict(
            field=key,
            owner=rows[key]["owner"],
            kind="measurement",
            sentence=0,
            unit="mm",
            affected=affected,
            prompt=f"What is the {_MEASURES[key]} in mm? Enter one positive decimal.{hint}",
        )


def _present(plan, answers):
    view = _render(plan, answers)
    try:
        view["question"] = _next(plan, answers, view)
    except FAIL:
        choice = plan.choices[len(answers)]
        view["warnings"].append(
            dict(
                sentence=choice.alternatives[0][0].sentence,
                reason="Unverified alternatives. Restate the assignment.",
            )
        )
    return view


def review(text, outputs=None):
    """Stateless preview. Use Session to receive a one-use answer token."""
    if conversation._family(text) != FAMILY:
        return conversation.review(text, outputs)
    return _present(_collect(text, outputs), ())


class Session:
    def __init__(self):
        self._pending = None

    def _publish(self, plan, answers, view):
        if q := view["question"]:
            q["token"] = secrets.token_urlsafe(24)
            self._pending = (plan, answers, copy.deepcopy(view))
        return view

    def start(self, text, outputs=None):
        self._pending = None
        if conversation._family(text) != FAMILY:
            legacy = conversation.Session()
            view = legacy.start(text, outputs)
            if (view["question"] or {}).get("token"):
                self._pending = legacy
            return view
        plan = _collect(text, outputs)
        return self._publish(plan, (), _present(plan, ()))

    def reply(self, answer):
        state, self._pending = self._pending, None
        require(state is not None)
        if isinstance(state, conversation.Session):
            return state.reply(answer)
        plan, answers, before = state
        q = before["question"]
        require(type(answer) is dict and answer.keys() == {"token", "field", "value", "revision"})
        require(all(type(v) is str for v in answer.values()))
        require(answer["token"] == q["token"] and answer["revision"] == before["revision"])
        require(answer["field"] == q["field"])
        if q["kind"] == "measurement":
            group = (Measurement(q["field"], literal(answer["value"])),)
        else:
            choice = plan.choices[len(answers)]
            matches = [group for name, group in choice.options() if name == answer["value"]]
            require(len(matches) == 1)
            group = matches[0]
        updated = answers + (group,)
        view = _present(plan, updated)
        _stable(before, view, updated)
        return self._publish(plan, updated, view)


def run(lines):
    session = Session()
    for raw in lines:
        try:
            require(len(raw) <= 65536)
            data = json.loads(raw, object_pairs_hook=unique)
            require(type(data) is dict)
            if data.keys() in ({"text"}, {"text", "outputs"}):
                require("outputs" not in data or type(data["outputs"]) is dict)
                yield session.start(**data)
            else:
                yield session.reply(data)
        except FAIL:
            session = Session()
            yield dict(status="hold", approved=False)


if __name__ == "__main__":
    for result in run(sys.stdin):
        print(json.dumps(result, allow_nan=False), flush=True)
