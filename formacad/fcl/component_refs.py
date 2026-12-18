"""Resolve a closed two-gear inventory independently of the dimension graph.

An identifier introduces a component, not a role. Keep the sentence that
supplied the count and the separate sentence that proved ownership.
"""

import re
from dataclasses import dataclass, field, replace

from . import assembly_slots as slots
from . import conversation, transmission
from .ground import segment
from .spec import require
from .transmission import ROLES, Assignment

_UNIT = r"(?:gear|wheel|gearwheel|pinion)"
_COUNT = r"([1-9][0-9]{0,5})"
_NAME = rf"(?:the )?(?:{_UNIT} )?([A-Z])"
_ORDINAL = r"(?:the )?(first|second|former|latter)(?: listed| mentioned)?(?: gear| wheel| one| count| tooth count)?"
_ROLE = rf"(?:the )?({slots._ROLE})"
_ACTION = r"(drives|turns|powers|is driven by|takes (?:its )?(?:drive|power) from)"
_REVERSE = {
    "is driven by",
    "takes power from",
    "takes its power from",
    "takes drive from",
    "takes its drive from",
}
_HINT = re.compile(
    r"\b(?:former|latter|first|second|other (?:gear|wheel)|its mate|drives|takes (?:its )?power from|driven by|tooth counts?|(?<!cut the )teeth|tooth|direction|backwards|opposite)\b",
    re.I,
)


def _identity(text):
    # Preserve case of standalone labels. A lower-case article is not gear A.
    return " ".join(
        re.sub(r"\b[A-Za-z]{2,}\b", lambda m: m[0].lower(), text)
        .replace("-tooth", " tooth")
        .split()
    )


@dataclass
class References:
    consumed: set = field(default_factory=set)
    facts: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    ambiguous: set = field(default_factory=set)
    pair: conversation.Choice | None = None

    def assign(self, fact, indices, **proof):
        self.consumed.update(indices)
        self.facts.append(fact)
        self.evidence[fact.field] = dict(support=sorted(indices), **proof)


def _directions(s, pattern):
    """Return one or two explicit role claims. Never infer from gear size."""
    if m := re.fullmatch(pattern + " " + _ACTION + " " + pattern, s):
        names = [m[1], m[3]]
        if m[2] in _REVERSE:
            names.reverse()
        return list(zip(names, ROLES, strict=True))
    if m := re.fullmatch(pattern + r" (?:is|as|acts as|will be) " + _ROLE, s):
        return [(m[1], slots._role(m[2]))]
    if m := re.fullmatch(_ROLE + r" (?:is|will be) " + pattern, s):
        return [(m[2], slots._role(m[1]))]
    if m := re.fullmatch(r"(?:use|make|choose) " + pattern + r" (?:as )?" + _ROLE, s):
        return [(m[1], slots._role(m[2]))]
    if m := re.fullmatch(
        pattern + r" (?:is )?" + _ROLE + r"(?:,? and |, )" + pattern + r" (?:is )?" + _ROLE, s
    ):
        return [(m[1], slots._role(m[2])), (m[3], slots._role(m[4]))]
    return []


def _named(s):
    if m := re.fullmatch(
        _NAME + r"(?: has| gets| carries| takes| with|:|,| =) " + _COUNT + " teeth", s
    ):
        return [(m[1], m[2])]
    if m := re.fullmatch(r"(?:the |a )?" + _COUNT + r" tooth " + _UNIT + r" ([A-Z])", s):
        return [(m[2], m[1])]
    if m := re.fullmatch(
        r"(?:the )?(?:gears|wheels) ([A-Z]) and ([A-Z]) (?:have|carry|get) "
        + _COUNT
        + r"(?: teeth)? and "
        + _COUNT
        + r" teeth,? respectively",
        s,
    ):
        return [(m[1], m[3]), (m[2], m[4])]
    for join in (", and ", " and ", ", "):
        if s.count(join) == 1:
            a, b = s.split(join)
            if not any("," in x or " and " in x for x in (a, b)):
                left, right = _named(a), _named(b)
                if len(left) == len(right) == 1:
                    return left + right
    return []


def _inventory(s):
    """Two counts with no ownership information. Consume the entire sentence."""
    s = re.sub(
        r"^(?:the |both |two |the two )?(?:spur )?(?:gears|wheels|gear set|gear pair|pair) (?:have|need|with|has|needs|consists of|are|are to have|are required with) ",
        "",
        s,
    )
    s, labelled = re.subn(
        r"^(?:the )?(?:gear )?tooth counts?(?: for the pair)?(?: are|:| of)? ", "", s
    )
    s = re.sub(
        r",? (?:in (?:no particular|either) order|order (?:unknown|undecided)|unordered)$", "", s
    )
    if labelled and (m := re.fullmatch(_COUNT + " and " + _COUNT, s)):
        return m.groups()
    for pattern in (
        _COUNT + r"(?: teeth)? and " + _COUNT + " teeth",
        r"(?:a )?" + _COUNT + " tooth " + _UNIT + r" and (?:a )?" + _COUNT + " tooth " + _UNIT,
        r"(?:one |the first )"
        + _UNIT
        + r" has "
        + _COUNT
        + r" teeth and the other(?: gear| wheel)? has "
        + _COUNT
        + r"(?: teeth)?",
    ):
        if m := re.fullmatch(pattern, s):
            return m.groups()


def _gears(spans, refs):
    counts, claims = [], []
    indices = set()
    for span in spans:
        i, s = span.index, _identity(span.quote)
        if len(s) > 768:
            continue
        if re.fullmatch(r"(?:ignore|remove|exclude|omit) (?:the )?" + _UNIT + r" [A-Z]", s):
            refs.ambiguous.add(i)
        elif inventory := _inventory(s):
            counts.extend((str(j), n, i) for j, n in enumerate(inventory))
        elif named := _named(s):
            counts.extend((name, n, i) for name, n in named)
        elif roles := _directions(s, _NAME):
            claims.extend(roles)
        elif roles := _directions(s, _ORDINAL):
            claims.extend(
                ("0" if name in {"first", "former"} else "1", role) for name, role in roles
            )
        else:
            continue
        indices.add(i)
    if not indices:
        return
    refs.consumed.update(indices)
    names = {name for name, _, _ in counts}
    # A third count, unresolved direction, or unconsumed alternative owner
    # invalidates the association. Allow independent dimensions to survive.
    if (
        refs.ambiguous
        or len(counts) != 2
        or len(names) != 2
        or any(
            p.index not in refs.consumed
            and (
                _HINT.search(p.quote)
                or re.search(r"\b(?i:gear|wheel) [A-Z]\b", p.quote)
                or any(re.search(rf"\b{name}\b", p.quote) for name in names if name.isalpha())
                or re.search(
                    r"\b(?:swap|reverse|switch|reassign|exchange|driver|driving|input|output|driven|follower)\b",
                    p.quote,
                    re.I,
                )
                and not transmission.member(p)
            )
            for p in spans
        )
    ):
        refs.ambiguous.update(indices)
        return
    if not claims:
        if counts[0][1] != counts[1][1]:
            refs.pair = conversation.Choice(
                "driver",
                tuple(
                    tuple(Assignment(k, n, i) for k, (_, n, i) in zip(ROLES, order, strict=True))
                    for order in (counts, counts[::-1])
                ),
            )
        else:
            refs.ambiguous.update(indices)
        return
    options = [
        order
        for order in (counts, counts[::-1])
        if all(order[ROLES.index(role)][0] == name for name, role in claims)
    ]
    if len(options) != 1:
        refs.ambiguous.update(indices)
        return
    for role, (name, n, i) in zip(ROLES, options[0], strict=True):
        refs.assign(Assignment(role, n, i), indices, component=name)


_AXES = {
    "shaft": r"shaft (?:diameter|od)",
    "key": r"(?:square )?key width",
    "face": r"(?:gear )?face width",
    "module": "module",
}


def _complement(spans, refs):
    """A mate can refer only to the opposite of one adjacent labelled gear."""
    for first, second in zip(spans, spans[1:]):
        if {first.index, second.index} & refs.consumed:
            continue
        a, b = _identity(first.quote), _identity(second.quote)
        explicit = re.fullmatch(
            _ROLE + r" (?:has|gets|carries|takes|needs|with) " + _COUNT + " teeth", a
        )
        mate = re.fullmatch(
            r"(?:its mate|the other (?:gear|wheel|one)) (?:has|gets|carries|takes|needs) "
            + _COUNT
            + " teeth",
            b,
        )
        if explicit and mate:
            role = slots._role(explicit[1])
            other = ROLES[1 - ROLES.index(role)]
            refs.assign(Assignment(role, explicit[2], first.index), {first.index})
            refs.assign(Assignment(other, mate[1], second.index), {first.index, second.index})


def _members(spans, refs):
    """Admit an adjacent equality only for the same axis on the other member."""
    for first, second in zip(spans, spans[1:]):
        if {first.index, second.index} & refs.consumed:
            continue
        if not (single := transmission.member(first)):
            continue
        role, fact = single
        axis = _AXES[fact.field]
        target = _identity(second.quote)
        match = re.fullmatch(
            _ROLE
            + rf"(?:'s)? (?:{axis} (?:is the same|matches)|(?:has|uses|takes|gets) the same {axis}|(?:has|uses|takes|gets) the same {axis} as (?:the )?({slots._ROLE}))",
            target,
        )
        if (
            match
            and slots._role(match[1]) != role
            and (not match[2] or slots._role(match[2]) == role)
        ):
            other = ROLES[1 - ROLES.index(role)]
            refs.assign(
                fact, {first.index, second.index}, members={role: first.index, other: second.index}
            )


def _shared(spans, refs):
    """Bind explicit shared quantities, including axis before or after value."""
    length = slots._LENGTH
    for span in spans:
        if span.index in refs.consumed or transmission._UNIT.search(span.quote):
            continue
        phrase = _identity(span.quote)
        if len(phrase) > 768:
            continue
        s = re.sub(
            r"^(?:(?:please )?(?:create|i need|make|build|design|lay out|model) (?:a |the )?(?:keyed |spur )*transmission (?:on|around|for|with) |(?:in |for )?(?:a |this |the )?(?:keyed |spur )*transmission[:,]? |fit (?:the gears|both) (?:to|on) )",
            "",
            phrase,
        )
        s = re.sub(r"^(?:a pair of |two |matching |both |use |the )+", "", s)
        s = re.sub(rf"({length}) (?:diameter|dia) shafts?\b", r"shaft diameter \1", s)
        s = re.sub(rf"\bshafts (?:of |are )?({length}) (?:in )?diameter\b", r"shaft diameter \1", s)
        s = re.sub(rf"\b({length}) wide (?:square )?keys?\b", r"key width \1", s)
        s = re.sub(rf"\b(?:square )?keys ({length}) wide\b", r"key width \1", s)
        s = re.sub(
            r"^(?:the )?gears (?:both |each )?(?:use|have|share) (?:a |the )?(?:common |same )?",
            "",
            s,
        )
        s = re.sub(
            r"^(?:both |each )?(?:input and output|driving and driven|driver and follower) (?:gears |wheels )?(?:use |share |have )?(?:a |the )?(?:common |same )?",
            "",
            s,
        )
        if phrase == s:
            continue
        parts = re.split(r" (?:and|with|on) (?:a |the )?(?:common |matching )?", s)
        if not 1 <= len(parts) <= 2:
            continue
        items = []
        for part in parts:
            if not re.fullmatch(
                rf"(?:shaft diameter|(?:gear )?face width|(?:square )?key width|module|backlash) (?:of |is )?{length}",
                part,
            ):
                break
            try:
                item = slots.assignments(transmission.FAMILY, replace(span, quote=part))
                require(len(item) == 1)
                k, term = next(iter(item.items()))
                items.append(Assignment(k, term, span.index))
            except ValueError:
                break
        if len(items) == len(parts) and len({a.field for a in items}) == len(parts):
            for fact in items:
                refs.assign(fact, {span.index})


def guard(plan):
    """Treat detached qualifications as counterevidence, never as headings."""
    for span in plan.book.spans:
        quote = span.quote.lower()
        if re.search(r"\b(?:direction|backwards|opposite|reversed)\b", quote):
            plan.book.block(span, "Restate the drive direction", set(ROLES))
        if re.search(
            r"\b(?:(?:just|only) (?:the )?(?:one|input|output|driver|driven)|"
            r"one (?:of (?:the |them|these)|only)|(?:input|output|driver|driven) only)\b",
            quote,
        ):
            # A detached "only one" may narrow a dimension that was
            # previously read as common. Do not silently share it.
            sources = {span.index}
            if not any(f.sentence == span.index for f in plan.facts):
                sources.add(span.index - 1)
            fields = {f.field for f in plan.facts if f.sentence in sources}
            if fields.intersection(ROLES):
                fields.update(ROLES)
            plan.book.block(span, "Restate the member scope", fields)
    return plan


def collect(text, outputs):
    """Partition fully understood groups from the remaining local clauses.

    The legacy parser receives inert headings in place of consumed groups,
    preserving sentence numbering. Never replay model spans against changed
    text. Restore original spans before producing any review or revision.
    """
    spans = segment(text)
    refs = References()
    _members(spans, refs)
    _shared(spans, refs)
    _gears(spans, refs)
    _complement(spans, refs)
    if not refs.consumed:
        return conversation._collect(text, outputs)
    if outputs is not None:
        conversation._prior(text, outputs)  # validate the original response contract
    rest = ". ".join(
        "Transmission" if span.index in refs.consumed else span.quote for span in spans
    )
    plan = conversation._collect(rest, None)
    book = plan.book
    require(len(book.spans) == len(spans))
    book.spans = spans
    for i in refs.ambiguous:
        book.block(spans[i - 1], "Unresolved component references", set(ROLES))
    facts = list(plan.facts)
    existing = {a.field for a in facts}
    for fact in refs.facts:
        if fact.field in existing:
            book.block(spans[fact.sentence - 1], "Competing component evidence", {fact.field})
        else:
            facts.append(fact)
            existing.add(fact.field)
    choices = list(plan.choices)
    if refs.pair:
        if set(ROLES) & existing or any(c.field == "driver" for c in choices):
            i = refs.pair.alternatives[0][0].sentence
            book.block(spans[i - 1], "Competing assignments", set(ROLES))
        else:
            choices.insert(0, refs.pair)
    return conversation.Plan(
        text, book, tuple(facts), tuple(choices), plan.evidence | refs.evidence
    )
