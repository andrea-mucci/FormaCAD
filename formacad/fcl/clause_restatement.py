"""Find locally restatable parts of one closed transmission specification.

The replacement strings are internal inputs to the frozen checker. They
are never evidence. Each must have a typed, source-bound user response.
"""

import re
from dataclasses import dataclass, replace
from itertools import combinations

from . import (
    clause_map,
    clause_recovery,
    map_review,
    pair_clauses,
    pair_evidence,
    scope_ledger,
    targeted_review,
)
from .decision import FAIL
from .drive_evidence import Member, _normal
from .spec import NUM, literal, require

# Match the entire heading as neutral context, a single stage and a
# keyed pair. A machine description or mounting restriction outside this
# grammar must be reviewed as a new request.
_ART = r"(?:(?:the|a|an|my|our|this) )?"
_PLACE = rf"for {_ART}(?:(?:small|test|bench|shop|workshop|lab) )?(?:bench|stand|rig|fixture|jig|demonstration|demonstrator|prototype|shop|workshop|trial)"
_ACTION = (
    r"(?:please )?(?:(?:i|we) (?:need|want|would like) |"
    r"(?:model|draw(?: up)?|draft|build|sketch|plan|prepare|detail|specify|provide|"
    r"create|make|set up|lay out|show|design|put together|work up) )?"
)
_STYLE = r"(?:(?:small|simple|compact|basic|mechanical|replacement|cad) ){0,2}"
_STAGE = r"(?:(?:one|single) stage )?"
_FORM = r"(?:(?:keyed|external|spur) ){0,3}"
_TITLE = rf"{_ART}(?:(?:drawing|layout|model|design) (?:of|for) {_ART})?{_STYLE}{_STAGE}{_FORM}(?:gear )?transmission"
_PAIR = (
    rf"(?:(?:(?:exactly |only |just )?(?:two|both) )?{_FORM}(?:gears|wheels)"
    rf"|{_ART}(?:(?:single|one) )?(?:pair of {_FORM}(?:gears|wheels)|{_FORM}(?:gear )?(?:pair|mesh)))"
)
_MOUNT = (
    r"(?: (?:on |with |mounted on )keyed shafts| keyed(?: (?:on|to) (?:their )?shafts)?"
    r"|,? each keyed (?:on|to) its own shaft| and a key on each shaft)?"
)
_ASSEMBLY = rf"(?:(?:{_ART}(?:one|single) stage (?:of|with) )?{_PAIR}{_MOUNT}|keyed shafts|{_ART}(?:just )?(?:one|single) {_FORM}(?:gear )?stage)"
_SCOPE = re.compile(
    rf"(?:{_PLACE},? )?{_ACTION}{_TITLE}"
    rf"(?: {_PLACE})?(?: (?:with|using|uses|as|having|consisting of|made up of|built around|on|for) {_ASSEMBLY})?"
    rf"(?: {_PLACE})?:?"
)


def _scope(s):
    raw = _normal(s.quote).lower().replace("-", " ")
    require(len(raw.split()) <= 32 and _SCOPE.fullmatch(raw))
    require(len(re.findall(r"\bstage\b", raw)) <= 1)
    return Change(
        s.index, "scope", "Transmission", dict(stages="1", gears="2", type="keyed_external_spur")
    )


# Cross-reference each name in its declaration and its contact clause.
# Capture both anchors before permitting any normalization of their syntax.
_GEAR = r"(?:(?:the )?(?:(?:external |spur )*gear|wheel|gearwheel|member) (?:(?:marked|identified as|tagged|named|called|labelled|labeled) )?)?"
_DECL = re.compile(
    rf"(?:please )?(?:give |cut |machine |specify |make |use |set )?{_GEAR}@"
    r"(?:[:,]? (?:has|gets|takes|needs|requires|carries|with|uses|is cut with|is to have|"
    r"(?:shall|must|should|will) have|is assigned|is given|is specified with|is made with)|[:,])?"
    r" (?:exactly |a total of )?# teeth"
)
_EDGE = re.compile(
    r"(?:please )?(?:(?:set|place|arrange|position|locate|put|keep|pair|bring|install) )?"
    r"@ (?:with|and|&) @ (?:so (?:that )?they |to |in |into |are in |must |shall |should )?"
    r"(?:direct |external |directly )?(?:mesh|engage|engagement|contact|mate)"
    r"(?: with (?:each other|one another)| together| directly| externally)?"
)


@dataclass(frozen=True)
class Change:
    index: int
    kind: str
    trial: str
    meaning: dict


def _declaration(span, shared):
    raw = _normal(span.quote)
    (name,) = shared.intersection(clause_recovery._ID.findall(raw))
    (count,) = clause_recovery._COUNT.findall(raw)
    frame = re.sub(rf"\b{name}\b", "@", raw).lower()
    require(_DECL.fullmatch(re.sub(rf"\b{count}\b", "#", frame)))
    m = Member(name, count, span.index)
    return Change(
        m.sentence,
        "declaration",
        f"Gear {name} has {count} teeth",
        dict(component=name, teeth=count),
    )


def _edge(span, shared):
    raw = _normal(span.quote)
    names = [name for name in clause_recovery._ID.findall(raw) if name in shared]
    require(len(set(names)) == len(names) == 2)
    frame = re.sub(r"\b(?:" + "|".join(names) + r")\b", "@", raw).lower()
    frame = re.sub(r"\b(?:the )?(?:gear|wheel|member) @", "@", frame)
    require(_EDGE.fullmatch(frame))
    return Change(
        span.index,
        "mesh",
        "The two gears mesh",
        dict(first=names[0], second=names[1], relation="mesh_only"),
    )


def _possibilities(spans):
    ids = [set(clause_recovery._ID.findall(s.quote)) for s in spans]
    shared = {
        name
        for name in set.union(*ids)
        if sum(name in group for group in ids) == 2
        and name.lower() not in map_review._DECL | map_review._MESH | map_review._SCOPE
    }
    for s in spans:
        try:
            if re.search(r"\btransmission\b", s.quote, re.I):
                yield _scope(s)
            elif map_review._TOOTH.search(s.quote):
                yield _declaration(s, shared)
            elif map_review._CONTACT.search(s.quote):
                yield _edge(s, shared)
        except FAIL:
            continue


def _structure(spans):
    """Minimum unique set of substitutions. Every other clause stays intact."""
    require(9 <= len(spans) <= 10)
    possible = list(_possibilities(spans))
    require(len(possible) <= 4)
    for size in range(len(possible) + 1):
        solutions = []
        for changes in combinations(possible, size):
            trial = spans.copy()
            for item in changes:
                trial[item.index - 1] = replace(trial[item.index - 1], quote=item.trial)
            try:
                (scope, members, mesh), _ = clause_recovery._structure(trial)
            except FAIL:
                continue
            names = {m.name for m in members}
            for item in changes:
                if item.kind == "mesh":
                    require(
                        item.index == mesh
                        and {item.meaning["first"], item.meaning["second"]} == names
                    )
                elif item.kind == "scope":
                    require(item.index == scope)
                else:
                    require(
                        any(
                            m.sentence == item.index
                            and m.name == item.meaning["component"]
                            and m.count == item.meaning["teeth"]
                            for m in members
                        )
                    )
            solutions.append((trial, changes, names))
        if solutions:
            (result,) = solutions
            return result
    raise ValueError("no local structural restatement")


# A difference of identified diameters is distinct from a radial allowance.
# Accept only positive bore-minus-shaft differences and explicit totals.
_BORE = r"(?:the |each |both )?(?:gear )?bores?"
_SHAFT = r"(?:the |each |both )?shafts?"
_BETWEEN = rf"between (?:{_BORE} and {_SHAFT}|{_SHAFT} and {_BORE})"
_PAIR_FIT = rf"(?:{_SHAFT} to {_BORE}|{_BORE} to {_SHAFT})"
_VALUE = rf"({NUM}) *mm"
_TOTAL = r"total (?:diametral |diametrical )?clearance(?: on (?:the )?diameter)?"
_ASSIGNED = r"(?: (?:is|of|at|to|=))?"
_FORMS = tuple(
    re.compile(frame)
    for frame in (
        rf"{scope_ledger._BORE} minus {scope_ledger._SHAFT} (?:equals|is|=) {_VALUE}",
        rf"{scope_ledger._BORE} {scope_ledger._BE}{_VALUE} (?:larger|greater) in diameter than {scope_ledger._SHAFT}",
        rf"{_TOTAL} {_BETWEEN}{_ASSIGNED} {_VALUE}",
        rf"{_VALUE} {_TOTAL} {_BETWEEN}",
        rf"total {_PAIR_FIT} clearance on (?:the )?diameter{_ASSIGNED} {_VALUE}",
        rf"clearance {_BETWEEN}{_ASSIGNED} {_VALUE} total on (?:the )?diameter",
        rf"{_PAIR_FIT} fit,? {_VALUE} {_TOTAL}",
    )
)


def _fit(span):
    raw = _normal(span.quote)
    require(len(clause_recovery._NUMBER.findall(raw)) == 1)
    raw = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", raw.lower())
    raw = re.sub(r"^(?:please )?(?:make|hold|set|allow|leave|give|specify) ", "", raw)
    (amount,) = {literal(m[1]) for frame in _FORMS if (m := frame.fullmatch(raw))}
    return Change(
        span.index,
        "bore_fit",
        f"Each bore diameter exceeds its shaft diameter by {amount} mm",
        dict(surface="shaft_to_bore", total_mm=amount),
    )


def prepare(text, spans, before, prior):
    single = scope_ledger.interfaces(spans)
    trial, edits, names = _structure(spans)
    changes = list(edits)
    for index in single:
        span = spans[index - 1]
        try:
            scope_ledger._propose(span, True)
        except FAIL:
            change = _fit(span)
            trial[index - 1] = replace(span, quote=change.trial)
            changes.append(change)
    require(changes and scope_ledger.interfaces(trial) == single)
    pattern = re.compile(r"\b(?:" + "|".join(names) + r")\b", re.I)
    # Recheck *unchanged* structure too. An older vocabulary screen may
    # accept a directional verb among mesh words or a second pair.
    (scope, members, mesh), _ = clause_recovery._structure(trial)
    require(not pattern.search(spans[scope - 1].quote))
    if not pair_clauses._HEADING.fullmatch(_normal(trial[scope - 1].quote)):
        _scope(trial[scope - 1])
    for m in members:
        raw = _normal(trial[m.sentence - 1].quote)
        if not pair_clauses.declaration(raw):
            _declaration(trial[m.sentence - 1], names)
    names_re = re.compile(pattern.pattern)
    edge = _normal(trial[mesh - 1].quote)
    try:
        pair_evidence._candidate(edge, names_re)
    except FAIL:
        require(set(names_re.findall(edge)) == names)
        require(
            re.fullmatch(
                r"(?:please )?(?:bring|place|put|move|set) @ (?:in|into) (?:direct |external )?mesh with @",
                names_re.sub("@", edge).lower(),
            )
        )
    for s in spans:
        if s.index not in (scope, mesh, *(m.sentence for m in members)):
            require(not pattern.search(s.quote))
            require(
                not re.search(
                    r"\b(?:same|common|shared|single) (?:[\w.]+ )*(?:shaft|key)\b(?! (?:diameter|width)\b)"
                    r"|\b(?:each|every) pair\b|\bacross (?:both|the two) gears\b",
                    _normal(s.quote),
                    re.I,
                )
            )
            require(not re.search(r"(?:MM|Mm|mM)\b", s.quote))
    try:
        book, plan, _ = scope_ledger.prepare(text, trial, before, prior, single)
    except FAIL:
        # A missing gap or a fully specified shared fit can leave no
        # measurement applications. Still require the complete old binder.
        require(not single)
        core, normalized = clause_recovery._structure(trial)
        _, plan = map_review._bind(normalized, text, prior, *core)
        book = scope_ledger.Ledger(scope_ledger._records(plan), {}, spans)
    # Rebuild all published evidence from the original spans, including
    # the map digest and the offsets used in the eventual driver proof.
    plan.book.spans = spans
    choice = plan.choices[0]
    refs = tuple(book.facts[k].sentence if k in book.facts else 0 for k in clause_map.AXES)
    claim = clause_map.Map(choice.inventory[0], choice.members, choice.relation, refs).validate(
        len(spans)
    )
    view = targeted_review._worksheet(text, before, claim, plan)
    return sorted(changes, key=lambda c: c.index), replace(book, spans=spans), plan, view


# A partial parser can extract one correct number and still miss an
# instruction later in its sentence. Verify the whole citation, even when
# the application was inherited from a previously actionable worksheet.
_LEAD = re.compile(
    r"^(?:please )?(?:aim for |go with |stick with |turn |machine |"
    r"give (?:the |both )?(?:pair|gears) |(?:the )?pair (?:needs|requires|takes) |"
    r"(?:the )?(?:specified|required|requested) )",
    re.I,
)


def _literal_witness(span):
    raw = _normal(span.quote)
    body, n = _LEAD.subn("", raw)
    require(n == 1)
    # A machining verb may precede a shaft dimension. Preserve both the
    # name and the exact value and require the remaining frame to end.
    body = re.sub(r"^((?:both |each )?shafts?) to (?:a )?", r"\1 ", body, flags=re.I)
    if m := re.fullmatch(rf"(?:both |each )?shafts? diameter of ({NUM} *mm)", body, re.I):
        body = f"shaft diameter {m[1]}"
    return scope_ledger._read(replace(span, quote=pair_clauses._measure(body)))


def unsupported(book, changes=()):
    """Return fields lacking a complete second reading of their original span."""
    changed = {c.index: c for c in changes if c.kind == "bore_fit"}
    blocked = {}
    for field, fact in book.facts.items():
        span = book.spans[fact.sentence - 1]
        try:
            if span.index in changed:
                verified = _fit(span)
                require(verified == changed[span.index] and field == "gap")
                require(fact.basis == "total" and verified.meaning["total_mm"] == fact.term)
            elif step := book.requirements.get(field):
                proposed, _ = scope_ledger._propose(span, bool(step.surface))
                require(proposed == step)
            else:
                reading = scope_ledger._read(span) or _literal_witness(span)
                require(reading == fact)
        except FAIL:
            blocked[field] = span.index
    return blocked
