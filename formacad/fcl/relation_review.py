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
from . import partial, transmission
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
            scope_sentences=list(self.inventory),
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


# The older feature guard treats every occurrence of "stage" as additional
# hardware. Discharge only a complete heading for an explicitly single stage.
_SINGLE = r"(?:one|single)[- ](?:(?:spur|gear) ){0,2}stage"
_SCOPE = re.compile(
    r"(?:(?:please )?(?:draw|draft|design|plan|model|sketch|specify|build|make|prepare|create|lay out|set up|(?:i|we) (?:need|want)) )?"
    rf"(?:(?:a|the|this) )?(?:(?:{_SINGLE}|two[- ]gear|keyed|external|spur|gear) ){{0,5}}transmission"
    rf"(?: (?:using|with) (?:(?:a )?{_SINGLE}|keys|keyed shafts(?: and (?:spur )?gears)?|(?:two )?(?:keyed |external |spur ){{0,3}}gears))?"
    r"(?: for (?:a |the )?(?:small |test |bench |lab |desktop |workshop ){0,2}(?:bench|rig|fixture|demonstration|jig|test|prototype))?",
    re.I,
)
_UNSET = re.compile(
    r"(?:(?:i|we) (?:have yet to |haven't |have not )(?:yet )?(?:decide|choose|chosen|decided|selected|assigned) "
    r"(?:(?:the )?(?:driving gear|driver|input gear)|which (?:one|gear|wheel) drives the other)(?: yet)?|"
    rf"(?:(?:put|place|set) {_MEMBER} and {_MEMBER} in mesh|mesh {_MEMBER} (?:with|and) {_MEMBER} together)|"
    rf"(?:which (?:one|gear) (?:drives|will drive) the other|is {_MEMBER} or {_MEMBER} the driver)\??)"
)
# These are bounded port statements that a user can explicitly restate.
# They are never used as directional proof.
_TRANSFER = re.compile(
    rf"(?:(?:feed|take|supply|send|apply|draw|deliver|extract|transmit) (?:the )?{drive_paths._MEDIA} (?:to|into|through|at|from|off) {_MEMBER}|"
    rf"(?:connect|couple|key|mount|fit|attach) {_MEMBER} directly (?:to|on|onto) (?:the )?(?:motor|load|input|output)(?: shaft)?)"
)


@dataclass(frozen=True)
class ScopedPlan(conversation.Plan):
    """Use covered clauses for scope checks and original text for every revision."""

    original: str

    def render(self, answers=()):
        source = conversation.Plan(
            self.original, self.book, self.facts, self.choices, self.evidence
        )
        return source.render(answers)


def _shared(span):
    """Normalize complete axis/quantity frames without dropping the fit basis."""
    text = evidence._normal(span.quote)
    if transmission.veto(text):
        return text
    axis, length = component_proposals._AXIS, component_proposals._LENGTH
    text = re.sub(
        r"^(?:please )?(?:target|choose|specify|select|allow|provide|give|leave|make|use|hold|keep|take|set|size) (?:an? |the )?",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"^(?:the )?requested (?=(?:total |fit )?(?:clearance|gap) )",
        "",
        text,
        flags=re.I,
    )
    if m := re.fullmatch(
        rf"(?:the )?({axis}) (?:should come to|is|should be|shall be|must be) ({length})",
        text,
        re.I,
    ):
        text = f"{m[1]} {m[2]}"
    elif m := re.fullmatch(rf"({length}) (?:for |of )?(?:the )?({axis})", text, re.I):
        text = f"{m[2]} {m[1]}"
    elif m := re.fullmatch(
        rf"(?:the )?({axis}) (?:(?:should|must|shall) be |is )?({length}) (greater than|more than|above|less than|smaller than|below) (?:the )?({axis})",
        text,
        re.I,
    ):
        op = "plus" if m[3].lower() in ("greater than", "more than", "above") else "minus"
        text = f"{m[1]} equals {m[4]} {op} {m[2]}"
    elif m := re.fullmatch(
        rf"(?:fit |use )?(?:both |each )?(keys?|shafts?|(?:gear )?faces?) (?:with |have |has |of )?(?:a )?(width|diameter)(?: of| to)? ({length})",
        text,
        re.I,
    ):
        noun = m[1].lower().removeprefix("gear ").rstrip("s")
        if (noun == "shaft") != (m[2].lower() == "diameter"):
            return span.quote
        text = f"{noun} {m[2]} {m[3]}"
    else:
        return drive_paths._shared(span).quote
    return component_proposals._shared_clause(text)


def _partition(spans, members):
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(m.name) for m in members) + r")\b")
    declarations = {m.sentence for m in members}
    inventory, rest, relation = [], [], 0
    for span in spans:
        text = evidence._normal(span.quote)
        i = span.index
        if i in declarations:
            pass
        elif drive_paths._INVENTORY.fullmatch(text) or _SCOPE.fullmatch(text):
            inventory.append(i)
        elif drive_paths._HEADER.fullmatch(text) or component_proposals._HEADER.fullmatch(text):
            pass
        else:
            frame = pattern.sub("@", text).lower().removeprefix("please ")
            names = pattern.findall(text)
            if any(rule.fullmatch(frame) for rule in (_NEUTRAL, _PORT, _UNSET, _TRANSFER)):
                require(not relation and len(names) == len(set(names)))
                relation = i
            else:
                require(not names)
                # A non-heading has to contribute a measurement. A stray
                # sentence cannot be made harmless by a later role answer.
                require(not dimensions._SCOPE.search(text))
                require(
                    not re.search(
                        r"\b(?:only|first|second|left|right|input|output|driver|driving|driven|follower|one|either|former|latter|idler|pinion|motor|load|extra|additional|another|third|except|unless|instead|optional)\b",
                        text,
                        re.I,
                    )
                )
                rest.append(_shared(span))
                continue
        rest.append("Transmission")
    return rest, relation, tuple(inventory)


def _plan(text, prior):
    spans = segment(text)
    declared = []
    for span in spans:
        item = drive_paths._declaration(span)
        if evidence._TOOTH.search(item.quote):
            item = replace(
                item,
                quote=re.sub(
                    r" is the (?:spur )?(?:gear|wheel) with (?=[0-9]+ teeth$)",
                    " has ",
                    item.quote,
                    flags=re.I,
                ),
            )
        declared.append(item)
    members = _members(declared)
    clauses, relation, inventory = _partition(spans, members)
    plan = partial._collect(". ".join(clauses), None)
    book = plan.book
    require(len(book.spans) == len(spans))
    require(not book.warnings and not book.unexplained and not book.withheld)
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
    plan = ScopedPlan(plan.text, book, plan.facts, (choice, *plan.choices), {}, text)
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
                r"(?: has| takes| gets| carries|:|,| =| with| is| [0-9])",
                text[token.end() :],
            )
        ):
            return True
    return False


def _verified_prior(plan):
    """Preserve already grounded roles even if the new binder abstains.

    A fallback must not withdraw a valid fit question. Verify both claims
    independently against the raw clauses, and account for every sentence.
    This path cannot add a role, create a proof or enable stage export.
    """
    if any(not plan.evidence.get(k, {}).get("component") for k in ROLES):
        return False
    try:
        book = plan.book
        require(not book.warnings and not book.unexplained and not book.withheld)
        require(not dimensions._SCOPE.search(plan.text))
        require(all(c.field == "gap" for c in plan.choices))
        candidates = evidence.enumerate_candidates(book.spans)
        proposal, proof = component_proposals._checked(
            book.spans, [("rules", c) for c in candidates]
        )
        rows = _rows(partial._render(plan, ()))
        for k in ROLES:
            require(plan.evidence[k]["component"] == proof[k]["component"])
            require(rows[k]["suggestion"] == proof[k]["count"])
            require(rows[k]["sentence"] == proof[k]["sentence"])
        covered = set(proposal.support()) | {f.sentence for f in plan.facts}
        covered.update(c.alternatives[0][0].sentence for c in plan.choices)
        for span in book.spans:
            if span.index not in covered:
                heading = re.sub(
                    r"^(?:please )?(?:i|we)(?: would|['’]d) like ",
                    "",
                    evidence._normal(span.quote),
                    flags=re.I,
                )
                require(_SCOPE.fullmatch(heading) or drive_paths._INVENTORY.fullmatch(heading))
        return True
    except FAIL:
        return False


def _resolve(text, proposals, two_gears):
    prior, proof = drive_review._resolve(text, proposals, two_gears)
    if not two_gears or proof or _verified_prior(prior):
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
                (
                    0,
                    "Restate the two gear declarations and the drive relationship separately.",
                )
            )
        return prior, None


def _show(plan, answers, proof, view):
    view = drive_review._clarify(plan, answers, view)
    if plan.choices and isinstance(choice := plan.choices[0], DriverChoice):
        if answers:
            proof = choice.proof(plan.original, answers[0])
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

    def __init__(self, *, two_gears=False):
        super().__init__(two_gears=two_gears)
        self._completed = None

    def start(self, text, proposals=None):
        self._pending = self._proof = self._completed = None
        if conversation._family(text) != FAMILY:
            return super().start(text, proposals)
        plan, self._proof = _resolve(text, proposals, self._two_gears)
        return self._publish(plan, (), partial._present(plan, ()))

    def _publish(self, plan, answers, view):
        view = _show(plan, answers, self._proof, view)
        if (
            self._two_gears
            and view.get("component_proof")
            and not any(
                view[k]
                for k in ("open_fields", "waiting", "question", "warnings", "unresolved_sentences")
            )
        ):
            # Never trust a client-modified worksheet when composing stages.
            self._completed = copy.deepcopy(view)
        return partial.Session._publish(self, plan, answers, view)

    def stage(self, position):
        """Project one complete, confirmed pair into a compound worksheet.

        The caller supplies its position in power-flow order. Stage one
        delivers to the common shaft. Stage two takes its input from it.
        """
        require(type(position) is int and position in (1, 2) and self._completed is not None)
        proof = self._completed["component_proof"]
        rows = _rows(self._completed)
        gears = {}
        for role in ROLES:
            member = proof[role]
            require(
                (member["count"], member["sentence"])
                == (rows[role]["suggestion"], rows[role]["sentence"])
            )
            gears[member["component"]] = int(member["count"])
        dimensions = {k: r["suggestion"] for k, r in rows.items() if k not in ROLES}
        shared = "driven" if position == 1 else "driver"
        return dict(gears=gears, dimensions=dimensions, intermediate=proof[shared]["component"])
