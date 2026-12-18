"""Proofs for a named two-gear transmission. Every edge needs a full clause.

A count citation establishes a name and a cardinality, never a role. A flow
citation establishes the roles, never a number. The same proof checker works
on model proposals and on locally enumerated identifiers.
"""

import re
from dataclasses import dataclass

from .spec import require
from .transmission import ROLES, Assignment

_NAME = re.compile(r"[A-Z][A-Za-z0-9_]{0,31}")
_COUNT = re.compile(r"[1-9][0-9]{0,5}")
_TOOTH = re.compile(r"\b(?:teeth|tooth)\b", re.I)
_PART = r"(?:spur )?(?:gear|wheel|gearwheel|pinion|member)"
_ENTITY = rf"(?:the )?(?:{_PART} (?:named |labelled |labeled |called )?)?@(?: {_PART})?"
# A name or quantity is replaced only after matching the original spelling.
_REQUEST = r"(?:(?:please )?(?:use|make|specify|give|provide|cut|fit|build|design|machine|set|choose|i (?:need|want)|we (?:need|want)) )?"
_QUANTITY = r"(?:a total of |exactly )?# teeth"
_BIND = r"(?:has|carries|gets|with|takes|uses|needs|requires|is cut with|to have|is to have|(?:shall|should|must|will) have)"
_DECLARATION = re.compile(
    _REQUEST + rf"(?:{_ENTITY}(?:[:,]? {_BIND}|[:,]| =)? {_QUANTITY}"
    rf"|{_QUANTITY} (?:on|for) {_ENTITY}"
    rf"|(?:the |a )?#[- ]tooth {_PART} (?:named |labelled |labeled |called )?@"
    rf"|{_ENTITY} (?:is )?(?:a )?#[- ]tooth {_PART}"
    rf"|(?:the )?tooth count (?:of|for) {_ENTITY}(?: is|:| =| to)? #(?: teeth)?"
    rf"|{_ENTITY}(?:'s)? tooth count(?: is|:| =| to)? #(?: teeth)?)"
)
_POWER = r"(?:power|torque|drive|motion|rotation)"
# Full predicate frames with ordered arguments. Passive voice and receipt
# reverse the edge. A mesh, relative size or mention order is never a flow.
_FORWARD = (
    r"drives|turns|rotates|powers|propels",
    r"(?:will|must|shall|is to) (?:drive|turn|rotate|power)",
    rf"(?:delivers|transmits|sends|passes|feeds|supplies|transfers) (?:the )?{_POWER} to",
)
_BACKWARD = (
    r"(?:is|will be|must be|shall be|is to be) (?:driven|turned|rotated|powered) by",
    rf"(?:takes|gets|receives|draws|accepts) (?:all )?(?:(?:the|its) )?{_POWER} from",
)
_PATH = rf"(?:(?:the )?{_POWER}(?: flow)? (?:flows |runs |passes |travels |moves |goes |is |is transmitted |is transferred )?|(?:transmit|route|send|transfer) (?:the )?{_POWER} )from"
_FRAMES = tuple(
    (re.compile(rf"{_ENTITY} (?:{'|'.join(predicates)}) {_ENTITY}"), reverse)
    for predicates, reverse in ((_FORWARD, False), (_BACKWARD, True))
) + (
    (re.compile(rf"(?:have|keep) {_ENTITY} (?:driven|turned|powered) by {_ENTITY}"), True),
    (re.compile(rf"{_POWER} (?:reaches|enters) {_ENTITY} from {_ENTITY}"), True),
    (
        re.compile(
            rf"{_POWER} is (?:supplied|transmitted|delivered|sent) to {_ENTITY} by {_ENTITY}"
        ),
        True,
    ),
    (re.compile(rf"{_PATH} {_ENTITY} (?:to|into) {_ENTITY}"), False),
    (re.compile(rf"(?:{_POWER} flow: )?{_ENTITY} (?:->|→) {_ENTITY}"), False),
    (re.compile(rf"(?:use |let )?{_ENTITY} (?:to )?drive {_ENTITY}"), False),
)
_ROLE = r"(input|driver|driving|output|driven|follower)(?: gear| wheel| member| side)?"
_LABELS = (
    re.compile(rf"{_ENTITY} (?:is|acts as|serves as|will be) (?:the )?{_ROLE}"),
    re.compile(rf"(?:the )?{_ROLE}(?: is|:) {_ENTITY}"),
    re.compile(rf"(?:use|make) {_ENTITY} (?:as )?(?:the )?{_ROLE}"),
)
_RESERVED = frozenset(
    "the gear wheel gearwheel tooth teeth pinion member shaft module clearance backlash key "
    "input output driver driven driving follower either other it first second former latter "
    "from to and or no not if unless power torque drive drives rotation".split()
)


@dataclass(frozen=True)
class Member:
    name: str
    count: str
    sentence: int

    def __post_init__(self):
        require(type(self.name) is str and _NAME.fullmatch(self.name))
        require(self.name.lower() not in _RESERVED)
        require(type(self.count) is str and _COUNT.fullmatch(self.count))
        require(type(self.sentence) is int and 1 <= self.sentence <= 40)


@dataclass(frozen=True)
class Proposal:
    driver: Member
    driven: Member
    flow: tuple[int, ...]

    def __post_init__(self):
        a, b = self.driver, self.driven
        require(a.name.lower() != b.name.lower() and a.count != b.count)
        require(1 <= len(self.flow) <= 2)
        require(all(type(i) is int and 1 <= i <= 40 for i in self.flow))
        require(len(set(self.flow)) == len(self.flow))
        require(not {a.sentence, b.sentence}.intersection(self.flow))

    def facts(self):
        for role, member in zip(ROLES, (self.driver, self.driven), strict=True):
            yield Assignment(role, member.count, member.sentence)

    def support(self):
        return sorted({self.driver.sentence, self.driven.sentence, *self.flow})


def _normal(s):
    require(len(s) <= 768 and not re.search(r"[@#]", s))
    return " ".join(s.split())


def _declaration(s, member):
    name = rf"\b{re.escape(member.name)}\b"
    count = rf"\b{member.count}\b"
    replaced, n = re.subn(name, "@", s)
    replaced, k = re.subn(count, "#", replaced)
    return n == k == 1 and bool(_DECLARATION.fullmatch(replaced.lower()))


def _inventory(spans, members):
    citations = {m.sentence for m in members}
    require({s.index for s in spans if _TOOTH.search(s.quote)} == citations)
    for i in citations:
        s = _normal(spans[i - 1].quote)
        items = [m for m in members if m.sentence == i]
        if len(items) == 1:
            require(_declaration(s, items[0]))
        else:
            parts = re.split(r",? and |, ", s, flags=re.I)
            require(len(parts) == 2)
            require(
                any(
                    _declaration(parts[0], a) and _declaration(parts[1], b)
                    for a, b in (items, items[::-1])
                )
            )


def _direction(s, pattern):
    names = pattern.findall(s)
    frame = pattern.sub("@", s).lower()
    if len(names) == 2:
        for predicate, reverse in _FRAMES:
            if predicate.fullmatch(frame):
                return dict(zip(ROLES, names[::-1] if reverse else names, strict=True))
        pieces = re.split(r",? and |, | while ", frame)
        require(len(pieces) == 2 and all(p.count("@") == 1 for p in pieces))
    else:
        require(len(names) == 1)
        pieces = [frame]
    claims = {}
    for part, name in zip(pieces, names, strict=True):
        match = next((m for label in _LABELS if (m := label.fullmatch(part))), None)
        require(match)
        role = "driver" if match[1] in ("input", "driver", "driving") else "driven"
        require(role not in claims)
        claims[role] = name
    return claims


def verify(spans, proposal):
    """Check all supporting clauses and return reproducible source offsets."""
    require(max(proposal.support()) <= len(spans))
    members = (proposal.driver, proposal.driven)
    _inventory(spans, members)
    names = "|".join(re.escape(m.name) for m in members)
    pattern = re.compile(rf"\b(?:{names})\b")
    claims = {}
    proof = {}
    for i in proposal.flow:
        edges = _direction(_normal(spans[i - 1].quote), pattern)
        require(claims.keys().isdisjoint(edges))
        claims.update(edges)
    require(claims == dict(zip(ROLES, (m.name for m in members), strict=True)))
    for span in spans:
        if span.index not in proposal.support():
            # A second reference, even in a sentence omitted from the proposal,
            # invalidates a closed proof. Preserve case for single-letter labels.
            require(not pattern.search(span.quote))
            require(
                not re.search(
                    r"\b(?:driver|driving|driven|follower|input|output|reverse\w*|swap|direction|"
                    r"opposite|instead|ignore|except|unless|maybe|if|perhaps|cancel|hypothetical)\b",
                    span.quote,
                    re.I,
                )
            )
    for fact, member in zip(proposal.facts(), members, strict=True):
        span = spans[fact.sentence - 1]
        proof[fact.field] = dict(
            component=member.name,
            count=member.count,
            sentence=span.index,
            name_start=span.start + re.search(rf"\b{member.name}\b", span.quote).start(),
            count_start=span.start + re.search(rf"\b{member.count}\b", span.quote).start(),
        )
    proof["flow"] = sorted(proposal.flow)
    return proof


def enumerate_candidates(spans):
    """Local ablation. Enumerate declarations and try both directions."""
    declarations = []
    flow = []
    for span in spans:
        if not _TOOTH.search(span.quote):
            continue
        for clause in re.split(r",? and |, ", _normal(span.quote), flags=re.I):
            names = re.findall(r"\b[A-Z][A-Za-z0-9_]{0,31}\b", clause)
            numbers = re.findall(r"\b[1-9][0-9]{0,5}\b", clause)
            require(len(numbers) == 1 and len(names) <= 8)
            for name in names:
                if name.lower() in _RESERVED:
                    continue
                m = Member(name, numbers[0], span.index)
                if _declaration(clause, m):
                    declarations.append(m)
    require(len(declarations) == 2)
    for span in spans:
        if span.index not in {m.sentence for m in declarations} and any(
            re.search(rf"\b{m.name}\b", span.quote) for m in declarations
        ):
            flow.append(span.index)
    return (Proposal(*declarations, tuple(flow)), Proposal(*reversed(declarations), tuple(flow)))
