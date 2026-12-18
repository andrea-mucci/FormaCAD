"""Find a single unresolved mesh clause in a closed two-gear request.

These checks license a question. They cannot establish either a direction
or the user's acceptance of a mesh. Every other sentence must independently
account for a declaration, pair scope or supported shared measurement.
"""

import re
from dataclasses import replace

from . import component_proposals, dimensions, drive_evidence, drive_paths
from . import relation_review as previous
from . import transmission
from .ground import segment
from .spec import require

# Accept combinations of stage, fastening and tooth form descriptors.
# Each count modifies its own noun. In particular two stages are never
# interchangeable with two wheels.
_HEADING = re.compile(
    r"(?:(?:please )?(?:i need|we need|i want|we want|i would like|we would like|"
    r"draw|draft|design|plan|model|sketch|build|make|prepare|create|lay out|set up|specify) )?"
    r"(?:(?:a|the|this) )?"
    r"(?:(?:single[- ]stage|one[- ]stage|two[- ](?:gear|wheel)|keyed|external|spur|gear) ){0,6}"
    r"transmission(?: (?:with|using|consisting of|made up of|for) "
    r"(?:(?:(?:exactly |just |only )?(?:two|2) |(?:a |one )?pair of )?"
    r"(?:keyed |external |spur ){0,3}(?:gears|wheels|gearwheels)(?: on keyed shafts)?|"
    r"keyed shafts|a single (?:gear )?stage))?:?",
    re.I,
)

# Each side of the predicate is either exactly one named participant
# or a collective reference to the caller's closed pair. A reference to
# another gear cannot hide inside a valid-looking relation.
_ITEM = r"(?:gear|wheel|gearwheel|member)"
_PART = rf"(?:the )?(?:(?:spur )?{_ITEM} )?@(?: {_ITEM})?"
_DUO = rf"(?:{_PART} (?:and|&) {_PART}|(?:the )?{_ITEM}s @ and @)"
_PAIR = rf"(?:{_DUO}|(?:(?:the|these|those|both|my|our) )?(?:(?:two|both) )?(?:spur )?{_ITEM}s|they|them|both|the pair)"
_MANNER = r"(?:(?:directly|externally|together) ){0,2}"
_STATE = r"(?:in (?:direct |external )?(?:mesh|engagement)|meshed|engaged|paired|mated)"
_ACTION = rf"(?:mesh(?:es)?|engages?|mates?|intermesh(?:es)?|(?:is |are |be |run |runs |sit |sits |go |goes |come |comes ){_MANNER}{_STATE})"
_MODE = r"(?:(?:should|must|shall|will|are to|is to|need to|needs to|have to|has to) )?"
_INTRO = r"(?:please )?(?:(?:i|we) (?:need|want|would like) (?:you to )?)?"
_CONTACT = re.compile(
    rf"{_INTRO}(?:(?:have|let|make|arrange for) )?(?:the teeth of )?(?:"
    rf"{_PART} {_MODE}{_MANNER}{_ACTION} {_MANNER}(?:(?:with|against) )?{_PART}"
    rf"|{_PAIR} {_MODE}{_MANNER}{_ACTION}(?: (?:with |against )?each other)?"
    rf"|(?:mesh|pair|mate|engage) {_PART} {_MANNER}(?:with|against|and) {_PART}"
    rf"|(?:mesh|pair|mate|engage) {_PAIR}"
    rf"|(?:put|place|set|keep|arrange|use|fit|run|have) {_PAIR} {_MANNER}{_STATE}"
    rf"|{_PAIR} (?:form|make|are) (?:a |the )?(?:meshing|mating|matched) pair"
    rf"|(?:a |the )?(?:direct |external )?mesh between {_PART} and {_PART}"
    r")(?: (?:directly|externally|together)){0,2}"
)
_SUBJECT = r"(?:the )?(?:driving gear|input(?: gear| side)?|driver|drive direction|power flow|direction of (?:power |torque )?flow|roles?|choice of driver)"
_STATUS = (
    r"(?:(?:is |are |remains? |has been |have been )?(?:still |as yet )?"
    r"(?:unknown|unclear|open|pending|undecided|unassigned|unspecified|unresolved|tbd|"
    r"to be (?:selected|chosen|decided|determined|confirmed))|"
    r"(?:has |have |is |are )?(?:not |yet to be )(?:yet |been ){0,2}"
    r"(?:selected|chosen|assigned|specified|set|decided|determined)(?: yet)?)"
)
_QUESTION = (
    rf"(?:which(?: (?:gear|wheel|member|one|of the two|of {_DUO}))?|who) "
    rf"(?:(?:shall|will|should|is to) )?(?:(?:be|is) {_SUBJECT}|(?:drives?|driving)(?: the other| the pair)?)"
)
_OPEN = re.compile(
    rf"(?:{_SUBJECT} {_STATUS}|(?:please )?(?:leave|keep) {_SUBJECT} (?:open|undecided|unspecified|unassigned)"
    rf"|(?:{_QUESTION}|(?:is|should|will) {_PART} or {_PART} (?:be )?{_SUBJECT})\??"
    rf"|(?:i|we) (?:haven't |have not |have yet to |still need to )(?:yet )?"
    rf"(?:decide|choose|chosen|decided|settled|specified|assigned|selected|picked|determined|know) (?:on )?(?:{_SUBJECT}|{_QUESTION})(?: yet)?)"
)


def _candidate(text, names):
    mentions = names.findall(text)
    if mentions:
        require(len(mentions) == len(set(mentions)) == 2)
    raw = names.sub("@", text).lower().replace("’", "'")
    require(_CONTACT.fullmatch(raw) or _OPEN.fullmatch(raw))


def _declaration(span):
    if span.quote.lower().startswith("the teeth of ") and not re.search(r"\b[0-9]", span.quote):
        return replace(span, quote="")
    if not drive_evidence._TOOTH.search(span.quote):
        return span
    raw = drive_paths._declaration(span).quote
    # Change complete cardinality frames only. Both tokens must occur
    # verbatim in the original statement for the subsequent offset proof.
    name = r"([A-Z][A-Za-z0-9_]{0,31})"
    qty = r"([1-9][0-9]{0,5})"
    part = r"(?i:(?:spur )?(?:gear|wheel|gearwheel))"
    if m := re.fullmatch(
        rf"(?:(?i:the )?{part} )?{name} (?i:is (?:the |an? )?){part} (?i:with) {qty} (?i:teeth)",
        raw,
    ):
        raw = f"{m[1]} has {m[2]} teeth"
    elif m := re.fullmatch(
        rf"(?i:(?:please )?(?:cut|assign|give|put|use|specify|set) )(?:(?i:the )?{part} )?{name}[:,]? (?i:(?:at |to |with )?){qty} (?i:teeth)",
        raw,
    ):
        raw = f"{m[1]} has {m[2]} teeth"
    return replace(span, quote=raw)


def _quantity(span):
    """Recognize shared nominal measures, preserving the operator and basis."""
    text = drive_evidence._normal(span.quote)
    require(not transmission.veto(text) and not dimensions._SCOPE.search(text))
    require(
        not re.search(
            r"\b(?:only|first|second|left|right|input|output|driver|driving|driven|"
            r"follower|one|former|latter|idler|pinion|motor|load|extra|additional|"
            r"another|third|except|unless|instead|optional)\b",
            text,
            re.I,
        )
    )
    axis = component_proposals._AXIS
    rhs = component_proposals._RHS
    length = component_proposals._LENGTH
    text = re.sub(
        r"^(?:please )?(?:(?:use|allow|choose|adopt|set|keep|take|make|provide|leave|give|hold|specify|pick|require) )?"
        r"(?:(?:the|a|an) )?(?:(?:common|shared|matching) )?",
        "",
        text,
        flags=re.I,
    )
    if m := re.fullmatch(
        rf"({axis})(?::| =| (?:to be|is to be|must be|shall be|should be|is|of|to|at|as|measures|equals|equal to|is equal to|matches)) ({rhs})",
        text,
        re.I,
    ):
        return component_proposals._shared_clause(f"{m[1]} equals {m[2]}")
    if m := re.fullmatch(
        rf"(?:both |each |the two )?(shafts?|(?:square )?keys?|(?:gear )?faces?) "
        rf"(?:(?:are|is|measure|measures|should be|must be|shall be|to be) )?({length}) (wide|in diameter|across|diameter)",
        text,
        re.I,
    ):
        noun = m[1].lower().split()[-1].rstrip("s")
        require((noun == "shaft") == ("diameter" in m[3].lower()))
        axis = "shaft diameter" if noun == "shaft" else f"{noun} width"
        return f"{axis} {m[2]}"
    return previous._shared(replace(span, quote=text))


def plan(text, prior):
    spans = segment(text)
    members = previous._members([_declaration(s) for s in spans])
    names = re.compile(r"\b(?:" + "|".join(m.name for m in members) + r")\b")
    declarations = {m.sentence for m in members}
    require(len(declarations) == 2)
    clauses = []
    relation = None
    for span in spans:
        raw = drive_evidence._normal(span.quote)
        if span.index in declarations:
            m = next(m for m in members if m.sentence == span.index)
            clauses.append(f"Gear {m.name} has {m.count} teeth")
        elif not names.search(raw) and any(
            x.fullmatch(raw)
            for x in (_HEADING, previous._SCOPE, drive_paths._INVENTORY, drive_paths._HEADER)
        ):
            clauses.append("Transmission")
        elif names.search(raw) or not re.search(
            r"\d|\b(?:module|backlash|clearance|gap|face|shaft|key|width|diameter)\b", raw, re.I
        ):
            require(relation is None)
            _candidate(raw, names)
            relation = span
            # This placeholder makes the prior binder test all alternatives.
            # It is never exposed, and no direction is assigned.
            clauses.append("The two gears mesh")
        else:
            clauses.append(_quantity(span))
    require(relation is not None)
    candidate = previous._plan(". ".join(clauses), prior)
    choice = candidate.choices[0]
    require(choice.members == members and choice.relation == relation.index)
    candidate.book.spans = spans
    return replace(candidate, original=text)


def evidence(plan):
    """This immutable plan is the sole source of all text and offsets."""
    choice = plan.choices[0]
    clauses = plan.book.spans
    members = []
    for m in choice.members:
        s = clauses[m.sentence - 1]
        item = dict(component=m.name, count=m.count, sentence=m.sentence)
        for word, key in ((m.name, "name_start"), (m.count, "count_start")):
            (hit,) = re.finditer(rf"\b{re.escape(word)}\b", s.quote)
            item[key] = s.start + hit.start()
        members.append(item)
    return dict(clause=vars(clauses[choice.relation - 1]).copy(), participants=members)
