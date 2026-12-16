"""Review a single explicit drawing correction against the model's actual sources.

All indices refer to the unmodified request. Only the private input to the older
checks may omit an obsolete measurement. No graph or neural role is edited here.
"""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

from formacad.inspect import design_binding_review as bindings
from formacad.inspect import design_consensus, design_language, design_scope
from formacad.models import design_text as text


# These are complete labels, never substring cues or guesses from magnitudes.
# In particular, "bushing length" alone doesn't establish the flange datum.
_LABELS = {
    "plate": {
        "length": "length|plate length|length along x|x dimension|length of the base",
        "width": "width|plate width|width along y|y dimension|breadth of the plate",
        "thickness": "thickness|plate thickness|plate gauge|stock thickness|thickness along z",
        "bore": "hole diameter|corner hole diameter|corner drill diameter|diameter of each through hole",
        "inset": "hole inset|hole inset from both edges|hole centre offset|hole center offset",
        "diameter": "pocket diameter|central pocket diameter|recess diameter|pocket od|diameter of the recess",
        "depth": "pocket depth|recess depth|depth of the recess",
    },
    "ring": {
        "diameter": "ring od|ring outer diameter|outside diameter of the ring|outer diameter of the ring",
        "bore": "ring id|ring bore|inside diameter of the ring|bore of the inner ring",
        "height": "common height|shared height|axial length of both parts",
        "wall": "seat wall|seat wall thickness|sleeve wall|wall of the outer sleeve",
    },
    "planter": {
        "diameter": "pot od|body od|outer diameter|outside diameter of the body",
        "height": "height|total height|body height|pot height|base to rim height|height of the pot",
        "wall": "side wall|sidewall|side wall thickness|wall of the pot|thickness at the sides",
        "floor": "floor|floor thickness|base thickness|bottom thickness|floor of the pot|thickness of the base",
        "ribs": "rib count|number of ribs|total number of ribs|number of ridges",
        "twist": "twist|rib twist|total rib twist|spiral sweep|turn of each rib",
        "drains": "drain count|number of drains|number of drainage holes|number of outlets",
        "bore": "drain diameter|drain hole diameter|diameter of each drain|outlet bore",
    },
    "shaft": {
        "diameter": "shaft od|shaft diameter|diameter of the shaft|rod diameter",
        "length": "shaft length|shaft overall length|length of the shaft|rod length",
        "height": (
            "bushing insertion depth|bush insertion depth|barrel length|bushing barrel length|"
            "insertion length of each bush|bush length excluding the flange|"
            "bushing length excluding the flange|barrel length without the flange|"
            "bush barrel length|length of each barrel|depth of each bush inside the housing|"
            "length of each bushing inside the housing|bush penetration"
        ),
        "wall": (
            "bush wall|bushing wall|bush wall thickness|bushing wall thickness|radial bush wall|"
            "wall of each bushing|bushing barrel wall|wall thickness of the bushes"
        ),
        "flange": (
            "flange thickness|axial flange thickness|thickness of each flange|flange gauge|"
            "thickness at the flange"
        ),
        "span": (
            "housing length|housing span|length of the housing|housing axial length|"
            "distance between housing faces"
        ),
        "shell": (
            "housing wall|housing wall thickness|wall of the housing|housing shell|"
            "housing radial wall|thickness of the housing wall"
        ),
    },
}
_GAPS = (
    "radial clearance|clearance per side|radial gap|gap per side|clearance each side|"
    "diametral clearance|diametral gap|diametral play|gap on diameter"
)
_SCOPE = {
    "shaft": (
        "",
        " at both fits",
        " at each interface",
        " for both fits",
        " for both mating pairs",
    ),
    "ring": ("", " at the fit", " between ring and seat"),
    "planter": ("", " for the saucer", " in the tray", " between pot and saucer", " at the saucer"),
}


def _labels(family):
    labels = dict(_LABELS[family])
    if family in _SCOPE:
        labels["clearance"] = "|".join(
            gap + scope for gap in _GAPS.split("|") for scope in _SCOPE[family]
        )
    if family in {"shaft", "ring"}:
        labels["tolerance"] = (
            "tolerance per mating diameter|tolerance on each fit diameter|"
            "tolerance on every mating diameter|tol per mating diameter"
        )
    return {
        tuple(label.split()): field for field, names in labels.items() for label in names.split("|")
    }


_INDEX = {family: _labels(family) for family in _LABELS}
_MAX_LABEL = max(len(label) for labels in _INDEX.values() for label in labels)
_END = {",", ";", ".", "!", "?", "|", "•"}
_CUES = {
    "plate": {"plate"},
    "ring": {"ring"},
    "shaft": {"shaft", "rod"},
    "planter": {"pot", "planter", "flowerpot"},
}
# A and B stand for entire verified phrases. A recognised fragment in a longer
# clause is insufficient, e.g. "do not replace A with B" is never a correction.
_OLD_FIRST = {
    "replace A with B",
    "change A to B",
    "revise A to B",
    "update A to B",
    "A is superseded by B",
    "A is replaced by B",
    "strike A and use B",
    "A was wrong . correction : B",
    "A was withdrawn . use B",
    "A was a typo , i meant B",
    "old value : A . new value : B",
    "original spec : A . now use B",
    "do not use A . use B",
    "omit A and use B",
    "move from A to B",
    "i wrote A . now use B",
    "i wrote A . make that B",
}
_NEW_FIRST = {
    "use A instead of B",
    "A replaces B",
    "A supersedes B",
    "keep A , not B",
    "use A , not B",
    "make it A , not B",
    "keep A and omit B",
    "use A . omit B",
    "now use A . do not use B",
    "now A . original : B",
    "A is final . disregard B",
    "A is correct . cancel B",
    "A takes the place of B",
    "current spec : A . obsolete : B",
}
_WITHDRAW = {
    "withdraw A",
    "disregard A",
    "retract A",
    "strike A",
    "cross out A",
    "cancel A",
    "ignore A",
    "do not use A",
    "do not keep A",
    "omit A",
    "omit the original A",
    "A is now undecided",
    "leave A off the drawing for now",
    "i take back A",
    "remove A from the spec",
    "strike this entry : A",
    "ignore this value : A",
    "retracted : A",
    "A is withdrawn",
    "A is cancelled",
    "A is canceled",
    "A is obsolete",
    "A is void",
    "A no longer applies",
    "A is no longer in force",
    "A is struck off the drawing",
    "A was checked and rejected",
    "A is wrong",
    "A is an old figure",
    "A is wrong , replacement pending",
    "A is an old figure , do not use it",
    "A . do not use it",
    "A . leave that dimension open",
    "i wrote A . leave that dimension open",
}
# Even if these words have entered the training vocabulary, the ordinary
# quantity multiset cannot prove that a withdrawn number remains valid.
_RISK = frozenset(
    """withdraw withdrawn withdrawing withdrawal cancel canceled cancelled disregard
    retract retracted remove removed ignore void voided rejected reject obsolete
    struck strike delete deleted discard discarded rescind rescinded revoke revoked
    superseded supersede supersedes replace replaced replaces replacement instead
    revise revised change changed update updated wrong incorrect typo invalid outdated
    old conflict conflicting contradiction simultaneous simultaneously incompatible
    neither never pending undecided omit omitted if unless maybe uncertain
    abandoned scrap scrapped nullified false supersession""".split()
)
_RISK_PHRASES = (
    "cross out",
    "take back",
    "no longer",
    "takes the place of",
    "must both hold",
    "both mandatory",
    "at the same time",
    "as well as",
    "also required",
    "also enforce",
    "both values",
    "both numbers",
    "must both apply",
    "require both",
    "keep both",
    "both apply",
    "both are required",
    "both are mandatory",
    "both must",
    "both hold",
    "retain both",
    "use both values",
    "still required",
    "leave that dimension open",
    "off the drawing",
)
_QUALIFIED = frozenset(
    "? not still earlier previous originally original prior retain mandatory unchanged nevertheless but".split()
)
_VIEWS = (
    ("from", "bottom", "to", "top", "viewed", "from", "above"),
    ("from", "base", "to", "rim", "viewed", "from", "above"),
    ("viewed", "from", "above"),
)
_GREETINGS = (
    ("hey",),
    ("greetings",),
    ("good", "morning"),
    ("good", "afternoon"),
    ("good", "evening"),
)


@dataclass(frozen=True)
class _Source:
    index: int
    start: int
    end: int
    field: str | None
    label: tuple[str, ...]
    unit: str | None
    qualifier: tuple[str, ...]


def _source(request, i, family):
    tokens, pos = request.tokens, request.positions[i]
    end = pos + 1
    unit = (
        tokens[end] if end < len(tokens) and tokens[end] in text.LENGTH_UNITS | text.ANGLE else None
    )
    end += int(unit is not None)
    stop = pos
    if stop and tokens[stop - 1] == "±":
        stop -= 1
    if stop and tokens[stop - 1] in {"=", ":", "at", "of", "is"}:
        stop -= 1
    labels = _INDEX.get(family, {})
    for start in range(max(0, stop - _MAX_LABEL), stop):
        label = tokens[start:stop]
        field = labels.get(label)
        if not field:
            continue
        if start and tokens[start - 1] == "the":
            start -= 1
        qualifier = tokens[stop:pos]
        if field == "twist" and end < len(tokens) and tokens[end] in bindings._CLOCK:
            qualifier += (tokens[end],)
            end += 1
            for view in _VIEWS:
                if tokens[end : end + len(view)] == view:
                    qualifier += view
                    end += len(view)
                    break
        return _Source(i, start, end, field, label, unit, qualifier)
    return _Source(i, pos, end, None, (), unit, ())


def _pattern(tokens, first, second=None):
    """Match only to the nearest drawing boundaries, preserving all other words."""
    start, end = first.start, (second or first).end
    while start and tokens[start - 1] not in _END:
        start -= 1
    while end < len(tokens) and tokens[end] not in _END:
        end += 1
    middle = ("A",)
    if second:
        middle += tokens[first.end : second.start] + ("B",)
    words = tokens[start : first.start] + middle + tokens[(second or first).end : end]
    return start, end, " ".join(words)


def _risk(tokens):
    phrase = " " + " ".join(tokens) + " "
    return bool(_RISK.intersection(tokens)) or any(" " + p + " " in phrase for p in _RISK_PHRASES)


def _withdrawal(tokens, source):
    """Allow a second clause only when it explicitly voids the preceding entry."""
    start, end, pattern = _pattern(tokens, source)
    if end < len(tokens) and tokens[end] in {",", ".", ";"}:
        stop = end + 1
        while stop < len(tokens) and tokens[stop] not in _END:
            stop += 1
        if pattern + " " + " ".join(tokens[end:stop]) in _WITHDRAW:
            return start, stop
        if (
            pattern == "A"
            and source.label
            and tokens[end + 1 : stop]
            in {("withdraw", *source.label), ("withdraw", "the", *source.label)}
        ):
            return start, stop
    return (start, end) if pattern in _WITHDRAW else None


def _value(request, source, family):
    """Independently check units, explicit fit basis and signed turn before comparison."""
    number = request.numbers[source.index]
    value = Decimal(number)
    field = source.field
    if "±" in source.qualifier and field != "tolerance":
        return None
    if field in {"drains", "ribs"}:
        return value if source.unit is None and number.isdecimal() and value > 0 else None
    if field == "twist":
        if source.unit not in text.ANGLE or not value:
            return None
        sign = next((bindings._CLOCK[w] for w in source.qualifier if w in bindings._CLOCK), None)
        if number.startswith(("+", "-")):
            return value if not sign or sign * value > 0 else None
        return sign * value if sign else None
    if source.unit not in text.LENGTH_UNITS or value <= 0:
        return None
    if source.unit.startswith(("cm", "cent")):
        value *= 10
    if field == "clearance":
        radial, diametral = bindings._basis(source.label)
        if radial == diametral:
            return None
        if radial != (family == "planter"):
            value *= 2 if radial else Decimal("0.5")
    return value


def _verified(request, proposal, roles, sources, active, old):
    program = proposal.program
    if not program or not active.field or active.field not in program.values:
        return False
    if (active.label, active.unit) != (old.label, old.unit):
        return False
    if (
        len(roles) != len(request.numbers)
        or roles[active.index] != active.field
        or roles[old.index] != "ignore"
    ):
        return False
    # No extra ignored values, repeated fields or ignored ordinary measurements.
    if Counter(role for role in roles if role != "ignore") != Counter(program.values.keys()):
        return False
    for source, role in zip(sources, roles, strict=True):
        if source == old:
            continue
        if (role == "ignore") != design_language.fixed_quantity(program, request, source.index):
            return False
        if source.field and source.field != role:
            return False
    family = program.ops[0]
    new_value, old_value = (_value(request, s, family) for s in (active, old))
    if new_value is None or old_value is None or new_value == old_value:
        return False
    if ("±" in active.qualifier) != ("±" in old.qualifier):
        return False
    if active.field == "twist" and (new_value * old_value < 0 or active.qualifier != old.qualifier):
        return False
    return float(new_value) == program.values[active.field]


@dataclass(frozen=True)
class _Review:
    request: text.Request
    sources: tuple[_Source, ...]
    reason: str | None = None
    obsolete: int | None = None
    withdrawn: int | None = None


def _review(request, proposal, roles):
    tokens = request.tokens
    families = [f for f, cues in _CUES.items() if cues.intersection(tokens)]
    family = families[0] if len(families) == 1 else None
    sources = tuple(_source(request, i, family) for i in range(len(request.positions)))
    conflict = _Review(request, sources, "conflicting-instructions")
    for a, b in zip(sources, sources[1:]):
        start, end, pattern = _pattern(tokens, a, b)
        if pattern not in _OLD_FIRST | _NEW_FIRST:
            continue
        active, old = (b, a) if pattern in _OLD_FIRST else (a, b)
        if not proposal.program or proposal.program.ops[0] != family:
            return conflict
        if proposal.roles and tuple(roles) != proposal.roles:
            return conflict
        if not _verified(request, proposal, roles, sources, active, old):
            return conflict
        # A question, a second change, or a further withdrawal needs clarification.
        remaining = tokens[:start] + tokens[end:]
        if _risk(remaining) or _QUALIFIED.intersection(remaining):
            return conflict
        checked = tokens[:start] + tokens[active.start : active.end] + tokens[end:]
        numbers = request.numbers[: old.index] + request.numbers[old.index + 1 :]
        positions = tuple(i for i, t in enumerate(checked) if t == text.SPECIAL[2])
        if len(positions) != len(numbers):
            return conflict
        return _Review(text.Request(checked, positions, numbers), sources, obsolete=old.index)
    for source in sources:
        bounds = _withdrawal(tokens, source)
        if not bounds:
            continue
        start, end = bounds
        if not source.field or sum(s.field == source.field for s in sources) != 1:
            return conflict
        remaining = tokens[:start] + tokens[end:]
        if (
            _risk(remaining)
            or _QUALIFIED.intersection(remaining)
            or _value(request, source, family) is None
        ):
            return conflict
        return _Review(request, sources, "missing-" + source.field, withdrawn=source.index)
    fields = [s.field for s in sources if s.field]
    return (
        conflict if _risk(tokens) or len(set(fields)) != len(fields) else _Review(request, sources)
    )


def _vocabulary(tokens, vocabulary):
    for greeting in _GREETINGS:
        n = len(greeting)
        if (
            tokens[:n] == greeting
            and tokens[n : n + 1] in {(",",), ("!",), (".",)}
            and not set(greeting).intersection(tokens[n:])
        ):
            return set(vocabulary).union(greeting)
    return vocabulary


def guard(request, proposal, vocabulary, *, roles=None, threshold=0.95):
    """Return only the original proposal or a refusal, with no change to the threshold."""
    selected = proposal.roles if roles is None else roles
    review = _review(request, proposal, selected)
    if review.reason and (proposal.program or review.withdrawn is not None):
        return text.Proposal(None, review.reason)
    return design_scope.guard(
        review.request, proposal, _vocabulary(request.tokens, vocabulary), threshold=threshold
    )


def decide(request, proposals, vocabulary, *, votes, threshold, roles=None):
    """Every voting seed must independently select the active occurrence."""
    selected = [None] * len(proposals) if roles is None else roles
    eligible = [
        guard(request, proposal, vocabulary, roles=assignment, threshold=0)
        for proposal, assignment in zip(proposals, selected, strict=True)
    ]
    return design_consensus.vote(eligible, votes=votes, threshold=threshold)


def trace(request, proposal, *, roles=None):
    """Report source occurrences in original reading order. Never used to repair a graph."""
    selected = proposal.roles if roles is None else roles
    review = _review(request, proposal, selected)
    result = []
    for source in review.sources:
        i = source.index
        role = selected[i] if i < len(selected) else None
        field = source.field or (role if role != "ignore" else None)
        if i == review.withdrawn:
            status = "withdrawn"
        elif i == review.obsolete:
            status = "superseded"
        elif not proposal.program or review.reason:
            status = "unresolved"
        elif design_language.fixed_quantity(proposal.program, request, i):
            status = "fixed"
            field = "bushings" if "shaft" in proposal.program.ops else "corner holes"
        elif role in proposal.program.values:
            status = "active"
        else:
            status = "unresolved"
        result.append(
            dict(
                index=i,
                token=request.positions[i],
                field=field,
                role=role,
                number=request.numbers[i],
                unit=source.unit
                or ("count" if status == "fixed" or field in {"ribs", "drains"} else None),
                label=" ".join(source.label),
                status=status,
            )
        )
    return result
