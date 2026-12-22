"""Partial, source-bound evidence for a caller-confirmed keyed spur pair.

Collect one row per sentence *before* attempting assembly. A cited quantity
may lack an owner, a convention, a unit or a prerequisite. It is never a
resolved dimension. Only a separate, complete binding can reach the planner.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, replace

from . import (
    clause_map,
    clause_recovery,
    clause_restatement,
    map_review,
    pair_clauses,
    pair_evidence,
    relation_review,
    scope_ledger,
    targeted_review,
)
from .clause_restatement import Change
from .decision import FAIL
from .drive_evidence import Member, _normal
from .ground import Span
from .spec import NUM, TERM, require
from .transmission import Assignment

# A scope has independent stage, inventory and mounting qualifiers. Consume
# whole phrases. A second inventory or stage is never neutral context.
_TYPE = r"(?:(?:keyed|external|spur) ){0,3}"
_PAIR = (
    rf"(?:(?:a |one |a single |just one )?(?:keyed )?pair of |(?:the )?two ){_TYPE}(?:gears|wheels)"
)
_MOUNT = (
    r"(?: on keyed shafts| keyed (?:on|to) (?:(?:their|the) )?(?:(?:own|separate) )?shafts"
    r"|,? each keyed (?:on|to) its own shaft)?"
)
_STAGE = r"(?:one|single) stage"
_INVENTORY = rf"(?:{_PAIR}{_MOUNT}|(?:a |one |a single ){_TYPE}(?:gear )?pair{_MOUNT})"
_SCOPE = re.compile(
    rf"(?:{clause_restatement._PLACE},? )?"
    rf"(?:{clause_restatement._ACTION}|(?:i|we)'d like |make up )"
    rf"(?:(?:shop |bench )?(?:sketch|layout|drawing|model) (?:of|for) )?"
    rf"(?:the |a |this )?(?:bench |shop )?(?:{_STAGE} )?{_TYPE}(?:gear )?transmission"
    rf"(?: (?:layout|assembly))?"
    rf"(?:(?:, | (?:with|using|comprising|consisting of|consists of|needs|from|for) )"
    rf"(?:(?:(?:a )?{_STAGE} (?:of|with) )?{_INVENTORY}|(?:a )?{_STAGE} with keyed shafts))?"
    rf"(?:,? in (?:a )?{_STAGE})?"
)


def _title(span):
    raw = _normal(span.quote)
    # Reject vague counts, multiple scopes and a shared shaft even if
    # their individual words would be valid in a pair description.
    require(not re.search(r"\b(?:same|common|shared) shaft\b", raw, re.I))
    require(len(re.findall(r"\bstage\b", raw, re.I)) <= 1)
    try:
        return clause_restatement._scope(span)
    except FAIL:
        title = raw.lower().replace("’", "'").replace("-", " ")
        require(len(title.split()) <= 36 and title.split().count("stage") <= 1)
        require(_SCOPE.fullmatch(title) or pair_clauses._HEADING.fullmatch(raw))
        return Change(
            span.index,
            "scope",
            "Transmission",
            dict(stages="1", gears="2", type="keyed_external_spur"),
        )


def _member(span, shared):
    raw = _normal(span.quote)
    if exact := pair_clauses.declaration(raw):
        _, name, _, count, _ = exact.split()
    else:
        try:
            return clause_restatement._declaration(span, shared)
        except FAIL:
            (name,) = shared.intersection(clause_recovery._ID.findall(raw))
            (count,) = clause_recovery._COUNT.findall(raw)
            frame = re.sub(rf"\b{name}\b", "@", raw).lower()
            frame = re.sub(rf"\b{count}\b", "#", frame)
            require(
                re.fullmatch(
                    r"(?:(?:on|for) (?:the )?(?:gear |wheel )?(?:called )?@,? (?:cut|use|give|i need|specify) # teeth"
                    r"|(?:there are|show|the drawing should show) # teeth on (?:the )?(?:gear |wheel )?@(?: gear)?"
                    r"|make @ the gear with # teeth)",
                    frame,
                )
            )
    member = Member(name, count, span.index)
    return Change(
        member.sentence,
        "declaration",
        f"Gear {name} has {count} teeth",
        dict(component=name, teeth=count),
    )


def _mesh(span, shared):
    raw = _normal(span.quote)
    names = [name for name in clause_recovery._ID.findall(raw) if name in shared]
    require(len(set(names)) == len(names) == 2)
    pattern = re.compile(r"\b(?:" + "|".join(names) + r")\b")
    try:
        pair_evidence._candidate(raw, pattern)
    except FAIL:
        try:
            return clause_restatement._edge(span, shared)
        except FAIL:
            require(
                re.fullmatch(
                    r"(?:(?:bring|place|put|move|set) @ (?:in|into) (?:direct |external )?mesh with @"
                    r"|(?:the )?teeth (?:on|of) @ (?:mesh with|engage) (?:those|the teeth) (?:on|of) @"
                    r"|mesh the teeth of @ with those of @"
                    r"|(?:the )?two gears @ and @ (?:should |shall |must )?mesh"
                    r"|arrange @ and @ as a meshing pair)",
                    pattern.sub("@", raw).lower(),
                )
            )
    return Change(
        span.index,
        "mesh",
        "The two gears mesh",
        dict(first=names[0], second=names[1], relation="mesh_only"),
    )


@dataclass(frozen=True)
class Row:
    span: Span
    change: Change | None = None
    fact: Assignment | None = None
    step: scope_ledger.Requirement | None = None
    issue: str | None = None

    def display(self, spans):
        item = dict(clause=vars(self.span).copy(), issue=self.issue)
        if self.change and not self.issue:
            item.update(kind=self.change.kind, statement=self.change.meaning.copy())
        if self.fact and not self.issue:
            book = scope_ledger.Ledger(
                {self.fact.field: self.fact},
                {self.fact.field: self.step} if self.step else {},
                spans,
            )
            item["measurement"] = next(book.entries([]))
        return item


# Decompose an explicit diametral fit into one pair of surfaces, one
# positive offset and one basis. A positional word such as "over" by
# itself doesn't decide whether clearance is radial or diametral.
_BORE = r"(?:(?:the|both|each|its|their) )?(?:gear )?bores?"
_SHAFT = r"(?:(?:the|both|each|its|their) )?shafts?"
_LINK = rf"(?:between {_BORE} and {_SHAFT}|between {_SHAFT} and {_BORE}|at {_SHAFT} and {_BORE} interface)"
_DIAMETER = r"(?:diametral|diametrical|total diametral|total) clearance"
_VALUE = rf"({NUM}) *mm"
_FITS = tuple(
    re.compile(frame)
    for frame in (
        rf"{_BORE} (?:need|needs|have|has|require|requires) {_VALUE} (?:of )?{_DIAMETER} over {_SHAFT}",
        rf"{_DIAMETER} {_LINK} (?:is|of|shall be|must be) {_VALUE}",
        rf"clearance {_LINK} (?:is|of|shall be|must be) {_VALUE} on (?:the )?diameter",
        rf"{_BORE} (?:diameter )?(?:must|shall|should) exceed {_SHAFT} (?:diameter )?by {_VALUE} in diameter",
        rf"{_BORE} diameter minus {_SHAFT} diameter (?:shall|must|should) be {_VALUE}",
    )
)


def _bore_fit(span):
    try:
        return clause_restatement._fit(span)
    except FAIL:
        raw = _normal(span.quote).lower()
        body = re.sub(r"^(?:the )?(?:required |specified )?", "", raw)
        (literal,) = {match[1] for frame in _FITS if (match := frame.fullmatch(body))}
        # Parse the typed difference through the existing checker too.
        return clause_restatement._fit(
            replace(span, quote=f"Bore diameter minus shaft diameter equals {literal} mm")
        )


def incompatible(span):
    """Apply the same exclusions before inherited and new confirmations.

    These are vetoes only. Passing them supplies no inventory, contact or
    direction evidence. A singular common axis cannot carry a spur pair.
    """
    raw = " ".join(span.quote.lower().replace("-", " ").split())
    if mixed_owner(span):
        return True
    if re.search(
        r"\b(?:pairs|stages|transmissions|idler|idlers)\b"
        r"|\b(?:two|three|four|second|additional|extra|another|2|3) "
        r"(?:(?:keyed|external|spur) )*(?:(?:gear |wheel )?pair|stage|transmission)\b"
        r"|\b(?:same|common|shared|single|one) (?:[a-z]+ ){0,2}(?:key|shaft)\b(?! (?:diameter|width)\b)",
        raw,
    ):
        return True
    if re.search(r"\b(?:gears|wheels|pair|transmission)\b", raw):
        mounting = re.sub(r"\beach keyed (?:on|to) its own shaft\b", "", raw)
        if re.search(r"\b(?:keyed|mounted) (?:on|to) (?:[a-z]+ ){0,3}shaft\b", mounting):
            return True
    # In a neutral mesh "run in mesh" describes contact. "A runs B"
    # specifies a direction and cannot be replaced by a driver question.
    return bool(
        re.search(
            r"\bruns?\b(?! (?:directly |externally )?in (?:direct |external )?mesh\b)",
            raw,
        )
    )


def mixed_owner(span):
    """A shaft keyway names one location. It does not assert two fits."""
    raw = " ".join(span.quote.lower().split())
    if not re.search(r"\b(?:clearance|gap|allowance|fits?)\b", raw):
        return False
    shaft = r"(?:shafts?|bores?|shaft[- ]to[- ]bore)"
    key = r"(?:keys?|keyways?|key[- ]to[- ]keyway)"
    if not (re.search(rf"\b{shaft}\b", raw) and re.search(rf"\b{key}\b", raw)):
        return False
    return not re.search(
        rf"\b(?:{shaft} and (?:the )?{key}|{key} and (?:the )?{shaft}) fits\b", raw
    )


def _measurement(span):
    """Keep terms unevaluated. Fit attribution is independent of basis."""
    raw = _normal(span.quote)
    require(not re.search(r"(?:MM|Mm|mM)\b|\d\s*in\b", raw))
    require(
        not re.search(
            r"\b(?:same|common|shared|single) (?:[\w.]+ )*(?:shaft|key)\b(?! (?:diameter|width)\b)"
            r"|\b(?:each|every) pair\b|\bacross (?:both|the two) gears\b",
            raw,
            re.I,
        )
    )
    single = bool(scope_ledger.interfaces([span]))
    try:
        proposal = scope_ledger._propose(span, single)
    except FAIL:
        if single:
            change = _bore_fit(span)
            fact = Assignment("gap", change.meaning["total_mm"], span.index, "total")
            return Row(
                span,
                change,
                fact,
                scope_ledger.Requirement(fact, "ownership", scope_ledger.BORE),
            )
        fact = clause_restatement._literal_witness(span)
        require(fact and fact.field != "gap")
        return Row(span, fact=fact)
    if proposal:
        step, _ = proposal
        return Row(span, fact=step.fact, step=step)
    fact = scope_ledger._read(span)
    require(fact and fact.field in clause_map.AXES)
    return Row(span, fact=fact)


def _identify(span, shared):
    require(not incompatible(span))
    raw = span.quote
    if re.search(r"\btransmission\b", raw, re.I):
        return Row(span, _title(span))
    if map_review._TOOTH.search(raw) and clause_recovery._COUNT.search(raw):
        # A repeated sentence opener is not a second candidate owner.
        # Test each identifier in the *whole* declaration frame.
        candidates = set()
        for name in shared.intersection(clause_recovery._ID.findall(raw)):
            try:
                match = _member(span, {name})
                if match.meaning["component"] == name:
                    candidates.add(name)
            except FAIL:
                continue
        if candidates or pair_clauses.declaration(_normal(raw)):
            return Row(span, _member(span, candidates))
    if map_review._CONTACT.search(raw) and shared.intersection(clause_recovery._ID.findall(raw)):
        return Row(span, _mesh(span, shared))
    return _measurement(span)


def collect(spans):
    """Retain unaffected clauses even if a sibling or prerequisite fails."""
    ids = [set(clause_recovery._ID.findall(span.quote)) for span in spans]
    shared = {
        name
        for name in set.union(*ids)
        if sum(name in group for group in ids) == 2
        and name.lower() not in map_review._DECL | map_review._MESH | map_review._SCOPE
    }
    groups = defaultdict(list)
    rows = {}
    for span in spans:
        try:
            item = _identify(span, shared)
        except FAIL:
            item = Row(span, issue="unread")
        rows[span.index] = item
        if item.fact:
            groups[item.fact.field].append(span.index)
        elif item.change:
            key = item.change.kind
            if key == "declaration":
                key += ":" + item.change.meaning["component"].casefold()
            groups[key].append(span.index)
    for indices in groups.values():
        if len(indices) > 1:
            for index in indices:
                rows[index] = Row(rows[index].span, issue="conflict")
    return list(rows.values())


def _trial(item):
    if not item.fact:
        return item.change.trial
    fact = item.fact
    if item.step and not TERM.fullmatch(fact.term):
        return clause_recovery.Application(
            fact.field, fact.term, fact.basis, fact.sentence
        ).normalized()
    if scope_ledger._read(item.span):
        return item.span.quote
    require(not TERM.fullmatch(fact.term))
    return f"{clause_recovery._LABELS[fact.field][0]} {fact.term} mm"


def bind(text, rows, before):
    """Require a bijection from the complete sheet back to the solver."""
    require(9 <= len(rows) <= 10 and not any(item.issue for item in rows))
    spans = [item.span for item in rows]
    single = scope_ledger.interfaces(spans)
    changes = [r.change for r in rows if r.change]
    (scope,) = [c.index for c in changes if c.kind == "scope"]
    (edge,) = [c for c in changes if c.kind == "mesh"]
    a, b = [
        Member(c.meaning["component"], c.meaning["teeth"], c.index)
        for c in changes
        if c.kind == "declaration"
    ]
    names = {a.name, b.name}
    require(names == {edge.meaning["first"], edge.meaning["second"]})
    pattern = re.compile(r"\b(?:" + "|".join(names) + r")\b", re.I)
    require(not pattern.search(spans[scope - 1].quote))
    require(not any(pattern.search(item.span.quote) for item in rows if item.fact))
    facts = {r.fact.field: r.fact for r in rows if r.fact}
    steps = {r.fact.field: r.step for r in rows if r.step}
    require(single == {q.fact.sentence for q in steps.values() if q.surface})
    trial = [replace(item.span, quote=_trial(item)) for item in rows]
    prior, proof = relation_review._resolve(text, None, True)
    require(not proof)
    claim, plan = map_review._bind(trial, text, prior, scope, (a, b), edge.index)
    require(scope_ledger._records(plan) == facts)
    plan.book.spans = spans
    view = targeted_review._worksheet(text, before, claim, plan)
    book = scope_ledger.Ledger(facts, steps, spans)
    blocked = clause_restatement.unsupported(book, changes)
    if blocked:
        # Only the extended diameter frame can need a different witness.
        require(blocked == {"gap": facts["gap"].sentence})
        fit = _bore_fit(spans[blocked["gap"] - 1])
        require(fit in changes and facts["gap"].basis == "total")
        require(
            steps["gap"].surface == scope_ledger.BORE
            and fit.meaning["total_mm"] == facts["gap"].term
        )
    # Preserve the already recognized structure. Only a nonstandard
    # statement needs a separate reply before the usual full map review.
    prompts = []
    for c in changes:
        raw = _normal(spans[c.index - 1].quote)
        if c.kind == "declaration" and pair_clauses.declaration(raw):
            continue
        if c.kind == "scope" and pair_clauses._HEADING.fullmatch(raw):
            continue
        if c.kind == "mesh":
            try:
                pair_evidence._candidate(raw, re.compile(pattern.pattern))
                continue
            except FAIL:
                # The earlier restatement verifier already accepts this
                # exact contact frame in the joint map confirmation.
                frame = re.sub(pattern.pattern, "@", raw).lower()
                if re.fullmatch(
                    r"(?:please )?(?:bring|place|put|move|set) @ (?:in|into) (?:direct |external )?mesh with @",
                    frame,
                ):
                    continue
        prompts.append(c)
    require(prompts or steps)
    return prompts, (book, plan, view)
