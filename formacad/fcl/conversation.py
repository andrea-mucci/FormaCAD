"""Offline transmission worksheet with one-use, ordered clarification turns."""

import copy
import json
import re
import secrets
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product

from . import (
    assembly_review,
    assembly_slots,
    cited_review,
    dimensions,
    followup,
    transmission,
)
from .console import unique
from .decision import FAIL
from .locators import MODELS, schema
from .spec import TERM, require
from .transmission import FAMILY, ROLES, Assignment


@dataclass(frozen=True)
class Choice:
    field: str
    alternatives: tuple[tuple[Assignment, ...], ...]

    def options(self):
        for group in self.alternatives:
            yield group[0].basis if self.field == "gap" else group[0].value, group

    def question(self, remaining):
        first, second = self.alternatives
        index = first[0].sentence
        if self.field == "driver":
            a, b = first
            return dict(
                field="driver",
                owner="input gear",
                unit="count",
                sentence=index,
                kind="ownership",
                affected=["driven"],
                options=[{item.field: item.value for item in group} for group in self.alternatives],
                prompt=f"Which gear drives the pair, {a.value} or {b.value} teeth? The other count goes to the output gear."
                + (" Next, confirm the fit clearance." if "gap" in remaining else ""),
            )
        affected = [k for k in remaining if k != "gap"]
        return dict(
            field="gap",
            owner=first[0].record()["owner"],
            unit="mm",
            sentence=index,
            kind="convention",
            affected=affected,
            options=[dict(convention=name, gap=group[0].value) for name, group in self.options()],
            prompt=f"Is {first[0].term} mm the total clearance or the clearance per side "
            f"({second[0].value} mm total)? Apply the total to both bore diameter and keyway width."
            + (" Use the total for dependent dimensions." if affected else ""),
        )


@dataclass(frozen=True)
class Plan:
    text: str
    book: dimensions.Ledger
    facts: tuple[Assignment, ...]
    choices: tuple[Choice, ...]
    evidence: dict

    def render(self, answers=()):
        ledger = copy.deepcopy(self.book)
        confirmed = []
        facts = list(self.facts)
        for turn, group in enumerate(answers, 2):
            for fact in group:
                facts.append(fact)
                confirmed.append(
                    dict(field=fact.field, value=fact.value, turn=turn, **fact.record())
                )
        for fact in facts:
            ledger.add(fact.field, fact.value, fact.sentence)
        pending = self.choices[len(answers) :]
        for choice in pending:
            ledger.withheld.update(a.field for a in choice.alternatives[0])
        view = followup._present(
            ledger, self.text, dimensions._result(ledger, self.text), confirmed
        )
        for row in view["fields"]:
            if "suggestion" in row:
                claim = next(
                    a for a in facts if a.field == row["field"] and a.sentence == row["sentence"]
                )
                row["assignment"] = claim.record()
        if pending:
            view["question"] = None
            view["unresolved_sentences"] = sorted(
                set(view["unresolved_sentences"]) | {c.alternatives[0][0].sentence for c in pending}
            )
        return assembly_review._attach(view, self.evidence)

    def publish(self, answers=()):
        view = self.render(answers)
        pending = self.choices[len(answers) :]
        if not pending:
            return view
        # Both interpretations must work. Feasibility can veto the question
        # but cannot provide the user's answer. Preserve unrelated evidence.
        try:
            require(not self.book.warnings and not self.book.unexplained)
            require(not dimensions._SCOPE.search(self.text))
            for path in product(*(c.alternatives for c in pending)):
                trial = self.render(answers + path)
                require(not trial["open_fields"] and not trial["question"])
                final = followup._rows(trial)
                for key, row in followup._rows(view).items():
                    if "suggestion" in row:
                        require(row == final[key])
        except FAIL:
            view["warnings"].append(
                dict(
                    sentence=pending[0].alternatives[0][0].sentence,
                    reason="Incomplete, conflicting or infeasible alternatives. Restate the assignment.",
                )
            )
        else:
            view["question"] = pending[0].question(view["open_fields"])
        return view


def _family(text):
    """Distinguish keyed transmissions from plain gear pairs without labels.

    This routes local evidence only. A response elicited for a different
    inventory must not be reinterpreted against the transmission schema.
    """
    require(type(text) is str and 0 < len(text) <= 4096)
    signature = all(
        re.search(r"\b(?:" + part + r")\b", text, re.I)
        for part in (
            "tooth|teeth",
            "module",
            "keys?|keyways?|keyed",
            "shafts?|axles?",
            "backlash|clearance|gap|keyways?",
        )
    )
    if signature and not re.search(
        r"\b(?:plate|slab|spindle|ornament\w*|vase|vessel|without|keyless|no keys?|unkeyed)\b",
        text,
        re.I,
    ):
        return FAMILY
    return schema(text)


def _prior(text, outputs):
    if outputs is not None:
        require(type(outputs) is dict and outputs.keys() == set(MODELS))
        require(all(type(v) is str and len(v) <= 16384 for v in outputs.values()))
    try:
        family = schema(text)
    except ValueError:
        family = None
    if family == FAMILY:
        return assembly_review.review(text, outputs)
    return dict(fields=[], unresolved_sentences=[])


def _collect(text, outputs):
    # Reuse the frozen reader's grounded suggestions, never its assumptions
    # about unresolved choices. No model supplies values or interprets a reply.
    prior = _prior(text, outputs)
    ledger = cited_review._blank(FAMILY, text)
    facts, orders, bases = [], [], []
    evidence = {}
    members = defaultdict(list)
    for span in ledger.spans:
        raw, i = span.quote, span.index
        old = {r["field"]: r for r in prior["fields"] if "suggestion" in r and r["sentence"] == i}
        if assembly_slots.heading(raw):
            continue
        scope = assembly_review._scope(FAMILY, raw)
        if one := transmission.member(span):
            role, assignment = one
            members[assignment.field].append((role, assignment))
            continue
        if transmission.veto(raw):
            ledger.block(span, "Unsupported owner or qualified measurement", scope)
            continue
        try:
            items, pair = transmission.clauses(span)
        except ValueError:
            if (
                i in prior["unresolved_sentences"]
                or assembly_slots.unsafe(raw)
                or (
                    not old
                    and (
                        scope
                        or re.search(
                            r"\d|[=+*/]|\b(?:diametral|total|side|flank|count|order|clearance|input|output|former|latter)\b",
                            raw,
                            re.I,
                        )
                    )
                )
            ):
                ledger.block(span, "Unresolved component or measurement", scope)
                continue
            items = [
                Assignment(k, r["suggestion"], i, "total" if k == "gap" else "nominal")
                for k, r in old.items()
            ]
            pair = None
        if pair:
            a, b = pair.values
            orders.append(
                Choice(
                    "driver",
                    tuple(
                        (Assignment("driver", x, i), Assignment("driven", y, i))
                        for x, y in ((a, b), (b, a))
                    ),
                )
            )
            continue
        by_key = {item.field: item for item in items}
        if any(
            k not in by_key
            or by_key[k].basis == "unspecified"
            or by_key[k].value != r["suggestion"]
            for k, r in old.items()
        ):
            ledger.block(span, "Conflicting interpretations", set(old) | set(by_key))
            continue
        for claim in items:
            k = claim.field
            if claim.basis == "unspecified":
                bases.append(
                    Choice(
                        "gap",
                        tuple((replace(claim, basis=b),) for b in ("total", "per_side")),
                    )
                )
            else:
                facts.append(claim)
                if old.get(k, {}).get("evidence"):
                    evidence[k] = old[k]["evidence"]

    for key, claims in members.items():
        # Both independent component citations must agree on one value.
        # Neither an unrelated claim nor repeated evidence for one side suffices.
        if (
            len(claims) == 2
            and {role for role, _ in claims} == set(ROLES)
            and len({f.value for _, f in claims}) == 1
            and not any(f.field == key for f in facts)
        ):
            facts.append(claims[0][1])
            evidence[key] = dict(members={role: f.sentence for role, f in claims})
        else:
            for _, f in claims:
                ledger.block(ledger.spans[f.sentence - 1], "Unverified shared dimension", {key})
    # Do not silently interpret an equation written against a side value as
    # one written against the total. The latter must be explicitly named.
    if any(f.basis == "per_side" for f in facts):
        for f in facts:
            if (m := TERM.fullmatch(f.term)) and m[1] == "gap":
                source = ledger.spans[f.sentence - 1]
                if not any(
                    label.lastgroup == "gap" and assembly_slots._TOTAL.search(label[0])
                    for label in assembly_slots._LABELS.finditer(source.quote.lower())
                ):
                    ledger.block(
                        source,
                        "Specify whether this link uses total clearance",
                        {f.field},
                    )
    for row in prior["fields"]:
        if row["state"] == "disputed":
            ledger.withheld.add(row["field"])
    choices = []
    for group, keys in ((orders, set(ROLES)), (bases, {"gap"})):
        if not group:
            continue
        if len(group) > 1 or any(a.field in keys for a in facts):
            for c in group:
                ledger.block(
                    ledger.spans[c.alternatives[0][0].sentence - 1],
                    "Competing assignments",
                    keys,
                )
        else:
            choices.append(group[0])
    return Plan(text, ledger, tuple(facts), tuple(choices), evidence)


def review(text, outputs=None):
    """Stateless preview. Use Session to obtain an answer token."""
    if _family(text) != FAMILY:
        return assembly_review.review(text, outputs)
    return _collect(text, outputs).publish()


class Session:
    """Bind each answer to the previous unmodified view. No CAD or approval."""

    def __init__(self):
        self._pending = None

    def _publish(self, plan, answers):
        view = plan.publish(answers)
        q = view["question"]
        if q and q["kind"] in ("ownership", "convention"):
            q["token"] = secrets.token_urlsafe(24)
            self._pending = (plan, answers, q["token"], view["revision"])
        return view

    def start(self, text, outputs=None):
        self._pending = None
        if _family(text) != FAMILY:
            previous = assembly_review.Session()
            view = previous.start(text, outputs)
            if (view["question"] or {}).get("token"):
                self._pending = previous
            return view
        return self._publish(_collect(text, outputs), ())

    def reply(self, answer):
        state, self._pending = self._pending, None
        require(state is not None)
        if isinstance(state, assembly_review.Session):
            return state.reply(answer)
        plan, answers, token, revision = state
        choice = plan.choices[len(answers)]
        require(type(answer) is dict and answer.keys() == {"token", "revision", "field", "value"})
        require(all(type(v) is str for v in answer.values()))
        require(answer["token"] == token and answer["revision"] == revision)
        require(answer["field"] == choice.field)
        selected = [group for name, group in choice.options() if name == answer["value"]]
        require(len(selected) == 1)
        return self._publish(plan, answers + (selected[0],))


def run(lines):
    session = Session()
    for line in lines:
        try:
            require(len(line) <= 65536)
            obj = json.loads(line, object_pairs_hook=unique)
            require(type(obj) is dict)
            if obj.keys() in ({"text"}, {"text", "outputs"}):
                require("outputs" not in obj or type(obj["outputs"]) is dict)
                yield session.start(**obj)
            else:
                yield session.reply(obj)
        except FAIL:
            session = Session()
            yield dict(status="hold", approved=False)


if __name__ == "__main__":
    for result in run(sys.stdin):
        print(json.dumps(result, allow_nan=False), flush=True)
