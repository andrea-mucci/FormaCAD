"""Clarify a missing drive edge without assigning new dimensions.

The caller, never the proposal, supplies the two-gear boundary. A reply is
evidence for the relationship only. All quantities stay on the original
worksheet. No program is executed or approved here.
"""

import copy
import re
from dataclasses import dataclass, replace
from fractions import Fraction

from . import component_proposals, conversation, dimensions, drive_paths, drive_review
from . import drive_evidence as evidence
from . import partial
from .decision import FAIL
from .followup import _rows
from .ground import segment
from .spec import require
from .transmission import FAMILY, ROLES, Assignment

_UNIT = r"(?:gear|wheel|gearwheel)"
_MEMBER = rf"(?:the )?(?:{_UNIT} )?@"
_NEUTRAL = re.compile(
    rf"(?:{_MEMBER} (?:meshes|is (?:in mesh|meshed|paired)) with {_MEMBER}|"
    rf"(?:the )?(?:gears |wheels )?{_MEMBER} and {_MEMBER} "
    r"(?:(?:are |must be |should be |shall be |will be )?(?:in mesh|meshed|paired|a pair)|"
    r"(?:(?:shall|should|must|will) )?mesh(?: (?:together|with each other|directly))?)|"
    rf"(?:mesh|pair) {_MEMBER} with {_MEMBER}|"
    r"(?:the )?(?:two |both )?(?:gears|wheels) (?:mesh(?: together)?|are in mesh)|"
    r"(?:the )?(?:input(?: gear)?|driver|driving gear|drive direction|direction of (?:power |torque )?flow|power flow|roles?) "
    r"(?:(?:is |are |has been )?(?:still |as yet )?(?:undecided|unspecified|unknown|unassigned|open|unresolved|to be (?:confirmed|decided|determined))|"
    r"(?:has |have |is |are )?not (?:yet )?(?:been )?(?:selected|chosen|specified|assigned|decided|set)(?: yet)?)|"
    r"which (?:one|gear|wheel) (?:is|should be|will be) the (?:input|driver|driving gear)\??)"
)
# A single port description may be *replaced* by the user's explicit
# assignment. Do not recover its meaning by guessing a direction. Exclude
# modifiers, alternatives, other parties, additional clauses and quantities.
_PORT = re.compile(
    rf"(?:(?:the )?(?:power|motion|torque|drive|rotation) (?:enters|leaves|exits|comes in|goes out|is (?:applied|supplied|taken|delivered|introduced)) "
    rf"(?:(?:the )?(?:pair|transmission|train|gearbox) )?(?:at|through|via|to|from|on) {_MEMBER}|"
    rf"{_MEMBER} (?:is |sits |goes |belongs |mounts |is mounted |is fitted )?(?:on|at) (?:the )?(?:motor|load|input|output|driving|driven)(?:[- ]side| end)(?: shaft)?|"
    rf"(?:connect|couple|key|mount|fit|attach) {_MEMBER} (?:to|on|onto) (?:the )?(?:motor|load|input|output)(?: shaft)?)"
)


@dataclass(frozen=True)
class DriverChoice(conversation.Choice):
    members: tuple
    relation: int
    inventory: tuple

    def options(self):
        for member, group in zip(self.members, self.alternatives, strict=True):
            yield member.name, group

    @property
    def support(self):
        return sorted(
            {m.sentence for m in self.members} | ({self.relation} if self.relation else set())
        )

    def question(self, remaining):
        choices = []
        for source, target in (self.members, self.members[::-1]):
            ratio = -Fraction(int(source.count), int(target.count))
            choices.append(
                dict(
                    driver=source.name,
                    driven=target.name,
                    driver_teeth=source.count,
                    driven_teeth=target.count,
                    output_per_input_turn=str(ratio),
                )
            )
        a, b = self.members
        prompt = (
            f"Which gear supplies the input, {a.name} ({a.count} teeth) or "
            f"{b.name} ({b.count} teeth)? The other gear receives the drive."
        )
        if self.relation:
            prompt += (
                f" Your answer will replace the direction information in sentence {self.relation}. "
                "If it contains another requirement, revise the request instead."
            )
        return dict(
            field="driver",
            owner="input gear",
            unit="identifier",
            kind="relationship",
            affected=["driven"],
            sentence=self.relation or a.sentence,
            support=self.support,
            options=choices,
            prompt=prompt,
        )

    def proof(self, text, group):
        proof = dict(
            sources=["reply"],
            turn=2,
            flow=[],
            inventory_sentences=list(self.inventory),
            assumption="Caller confirmed exactly two gears with opposite roles",
        )
        if self.relation:
            proof["clarified_sentence"] = self.relation
        spans = segment(text)
        for fact in group:
            member = next(m for m in self.members if m.count == fact.value)
            span = spans[member.sentence - 1]

            def offset(token):
                return span.start + re.search(rf"\b{re.escape(token)}\b", span.quote).start()

            proof[fact.field] = dict(
                component=member.name,
                count=member.count,
                sentence=member.sentence,
                name_start=offset(member.name),
                count_start=offset(member.count),
            )
        return proof


def _members(spans):
    """Match the two declarations independently, without a fabricated edge."""
    members = []
    for span in spans:
        if not evidence._TOOTH.search(span.quote):
            continue
        for clause in re.split(r",? and |, ", evidence._normal(span.quote), flags=re.I):
            (count,) = re.findall(r"\b[1-9][0-9]{0,5}\b", clause)
            candidates = []
            for name in re.findall(r"\b[A-Z][A-Za-z0-9_]{0,31}\b", clause):
                if name.lower() in evidence._RESERVED:
                    continue
                m = evidence.Member(name, count, span.index)
                if evidence._declaration(clause, m):
                    candidates.append(m)
            (member,) = candidates
            members.append(member)
    a, b = members
    require(a.name.casefold() != b.name.casefold() and a.count != b.count)
    evidence._inventory(spans, members)
    return a, b


def _partition(spans, members):
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(m.name) for m in members) + r")\b")
    declarations = {m.sentence for m in members}
    inventory, rest, relation = [], [], 0
    for span in spans:
        text = evidence._normal(span.quote)
        i = span.index
        if i in declarations:
            pass
        elif drive_paths._INVENTORY.fullmatch(text):
            inventory.append(i)
        elif drive_paths._HEADER.fullmatch(text) or component_proposals._HEADER.fullmatch(text):
            pass
        else:
            frame = pattern.sub("@", text).lower().removeprefix("please ")
            names = pattern.findall(text)
            if _NEUTRAL.fullmatch(frame) or _PORT.fullmatch(frame):
                require(not relation and len(names) == len(set(names)))
                relation = i
            else:
                require(not names)
                # A non-heading has to contribute a measurement. A stray
                # sentence cannot be made harmless by a later role answer.
                rest.append(drive_paths._shared(span).quote)
                continue
        rest.append("Transmission")
    return rest, relation, tuple(inventory)


def _plan(text, prior):
    spans = segment(text)
    members = _members([drive_paths._declaration(s) for s in spans])
    clauses, relation, inventory = _partition(spans, members)
    plan = partial._collect(". ".join(clauses), None)
    book = plan.book
    require(len(book.spans) == len(spans))
    require(not book.warnings and not book.unexplained and not book.withheld)
    require(not dimensions._SCOPE.search(text))
    require(not any(f.field in ROLES for f in plan.facts))
    require(all(c.field == "gap" for c in plan.choices))
    facts = [*plan.facts, *(c.alternatives[0][0] for c in plan.choices)]
    require(len({f.field for f in facts}) == len(facts))
    covered = {f.sentence for f in facts}
    require(all(c == "Transmission" or i in covered for i, c in enumerate(clauses, 1)))
    book.spans = spans
    choices = tuple(
        tuple(Assignment(role, m.count, m.sentence) for role, m in zip(ROLES, order, strict=True))
        for order in (members, members[::-1])
    )
    choice = DriverChoice("driver", choices, members, relation, inventory)
    plan = replace(plan, text=text, choices=(choice, *plan.choices), evidence={})
    # Never replace any dimension or source even when the previous reader
    # supported only part of the request. Preserve its evidence as well.
    old = partial._render(prior, ())
    current = _rows(partial._render(plan, ()))
    for row in old["fields"]:
        if "suggestion" in row:
            target = current[row["field"]]
            require(all(target.get(k) == v for k, v in row.items() if k != "evidence"))
            if "evidence" in row:
                plan.evidence[row["field"]] = copy.deepcopy(row["evidence"])
    return plan


def _has_label(text):
    if not evidence._TOOTH.search(text):
        return False
    # A rejected declaration may itself be malformed. Count an apparent
    # label as a reason to hold, never as proof of the gear's existence.
    for token in re.finditer(r"\b[A-Z][A-Za-z0-9_]{0,31}\b", text):
        if token[0].lower() in evidence._RESERVED:
            continue
        if (
            token.start()
            or len(token[0]) == 1
            or re.match(
                r"(?: has| takes| gets| carries|:|,| =| with| is| [0-9])", text[token.end() :]
            )
        ):
            return True
    return False


def _resolve(text, proposals, two_gears):
    prior, proof = drive_review._resolve(text, proposals, two_gears)
    if not two_gears or proof:
        return prior, proof
    try:
        return _plan(text, prior), None
    except FAIL:
        # A legacy bare-count question cannot resolve a named, unverified
        # inventory. Keep unrelated measurements visible, withhold the roles.
        if any(_has_label(s.quote) for s in prior.book.spans):
            prior.book.withheld.update(ROLES)
            prior = replace(prior, choices=())
            prior.book.warnings.add(
                (0, "Restate the two gear declarations and the drive relationship separately.")
            )
        return prior, None


def _show(plan, answers, proof, view):
    view = drive_review._clarify(plan, answers, view)
    if plan.choices and isinstance(choice := plan.choices[0], DriverChoice):
        if answers:
            proof = choice.proof(plan.text, answers[0])
        else:
            if view["question"]:
                view["question"]["support"] = choice.support
            view["unresolved_sentences"] = sorted(
                set(view["unresolved_sentences"]) | set(choice.support)
            )
    if proof:
        view["component_proof"] = copy.deepcopy(proof)
    return view


def review(text, proposals=None, *, two_gears=False):
    """Without an explicit closed-pair contract, retain the previous reader."""
    require(type(two_gears) is bool)
    if conversation._family(text) != FAMILY:
        return partial.review(text)
    plan, proof = _resolve(text, proposals, two_gears)
    return _show(plan, (), proof, partial._present(plan, ()))


class Session(drive_review.Session):
    """A missing drive edge is answered with the exact driver identifier."""

    def start(self, text, proposals=None):
        self._pending = self._proof = None
        if conversation._family(text) != FAMILY:
            return super().start(text, proposals)
        plan, self._proof = _resolve(text, proposals, self._two_gears)
        return self._publish(plan, (), partial._present(plan, ()))

    def _publish(self, plan, answers, view):
        return partial.Session._publish(
            self, plan, answers, _show(plan, answers, self._proof, view)
        )
