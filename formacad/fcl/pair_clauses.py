"""Compositional normalization for a closed, named spur pair.

Match entire clauses. A measurement needs a quantity axis, an exact
magnitude with units or a typed expression, and a shared owner. This layer
never chooses a driver, fills in a length or evaluates an expression.
"""

import re

from . import component_proposals as expressions
from . import drive_evidence, transmission
from .decision import FAIL
from .spec import require

_ART = r"(?:(?:the|a|an|my|our|this) )?"
_REQUEST = (
    r"(?:please )?(?:(?:i|we)(?: want| need| would like|['’]d like| have|['’]m using)"
    r"|set|choose|use|make|specify|adopt|leave|give|allow|provide|take|keep|fit|hold|"
    r"machine|cut|start with|start|require|pick|select|have) "
)
_DESIGN = rf"(?:(?:please )?(?:draw|build|design|model|sketch|specify|prepare|lay out|set up|create|make|plan) |{_REQUEST})?"
_GEAR = r"(?:keyed |external |spur ){0,3}(?:gear|wheel|gearwheel)"
_STAGE = r"(?:(?:single|one)[- ]stage|(?:two|2)[- ](?:gear|wheel)|keyed|external|spur|gear|small|simple|parametric)"
_TITLE = rf"{_DESIGN}(?:{_ART}(?:model|layout) (?:of|for) )?{_ART}(?:{_STAGE} ){{0,6}}transmission"
_PAIR = rf"(?:(?:(?:just |exactly |only )?(?:two|2) |{_ART}(?:single )?pair of )?{_GEAR}s|{_ART}(?:one |single )?{_GEAR} pair)"
_HEADING = re.compile(
    rf"(?:{_TITLE}(?: (?:with|using|built around|consisting of|made up of|for|as|on) "
    rf"(?:{_PAIR}(?: (?:on keyed shafts|with external teeth))?|"
    rf"keyed shafts(?: and {_GEAR}s)?|(?:just )?(?:a single|one) (?:gear )?stage))?"
    rf"|{_DESIGN}{_PAIR} for {_ART}transmission)"
    r"(?: for (?:me|(?:(?:a|the|my) )?(?:(?:small|test|tabletop|bench|lab|desktop|workshop) ){0,2}"
    r"(?:bench|rig|fixture|demonstration|jig|test|model|prototype)))?:?",
    re.I,
)

# Keep the lexical evidence for each number. Qualifiers about modules,
# widths and tooth form outside these declaration frames are separate.
_ID = r"(?:(?:the )?" + _GEAR + r" )?@"
_TYPED = rf"(?:#[- ]tooth {_GEAR}|(?:{_GEAR}|one) with # teeth)"
_DECL = re.compile(
    rf"(?:{_ID} (?:is )?{_ART}{_TYPED}"
    rf"|{_ART}{_TYPED} (?:is |called |named |labelled |labeled )?@"
    rf"|(?:please )?(?:label|call|name|designate|mark) {_ART}{_TYPED} (?:as )?@"
    rf"|{_ID} (?:has|gets|takes|needs|requires) {_ART}(?:tooth count|set) of #(?: teeth)?"
    rf"|(?:please )?(?:give|cut|set|assign|specify|make|put|use) {_ID}[:,]? (?:at |to |with |a set of )?# teeth"
    rf"|(?:please )?(?:cut|put|place|count|assign|allow|provide|i count|use) # teeth (?:on|for|to) {_ID})"
)


def declaration(text):
    """Return one normalized positive declaration, or no match."""
    if not drive_evidence._TOOTH.search(text):
        return
    counts = re.findall(r"\b[1-9][0-9]{0,5}\b", text)
    if len(counts) != 1:
        return
    (count,) = counts
    found = []
    for token in re.finditer(r"\b[A-Z][A-Za-z0-9_]{0,31}\b", text):
        name = token[0]
        if name.lower() in drive_evidence._RESERVED:
            continue
        member = drive_evidence.Member(name, count, 1)
        raw = text[: token.start()] + "@" + text[token.end() :]
        frame = re.sub(rf"\b{count}\b", "#", raw.lower())
        if _DECL.fullmatch(frame) or drive_evidence._declaration(text, member):
            found.append(name)
    if found:
        (name,) = found
        return f"Gear {name} has {count} teeth"


# Shared dimension phrases. Use the same axis vocabulary in reverse order
# around a length. Width and diameter are deliberately not interchangeable.
_LENGTH = expressions._LENGTH
_PREFIX = re.compile(rf"^(?:{_REQUEST})?{_ART}(?:common |shared )?", re.I)
_OWNERS = (
    (r"(?:both|each|the two|the) (?:gears?|wheels?)", ("face width", "module", "backlash")),
    (r"(?:the )?(?:teeth|mesh)", ("module", "backlash")),
    (r"(?:the )?(?:shaft and key )?fits(?: each)?", ("clearance", "total clearance")),
    (
        r"(?:them|both)",
        (
            "module",
            "face width",
            "backlash",
            "key width",
            "shaft diameter",
            "clearance",
            "total clearance",
        ),
    ),
)
_ATTRIBUTED = tuple(
    (
        re.compile(
            rf"^(?:{_REQUEST})?{owner} (?:(?:are|have|has|use|take|need|needs|get|gets|to) )?{_ART}(?:common |shared )?",
            re.I,
        ),
        targets,
    )
    for owner, targets in _OWNERS
)
_LINK = r"(?: is| are| of| to| at| measures?| should be| shall be| must be| to be| equals| is to be| =|:)?"
_NOUN = {
    "module": r"(?:gear )?module",
    "shaft diameter": r"(?:(?:both |each )?(?:keyed )?shaft diameter|diameter of (?:both |each )?shafts?)",
    "key width": r"(?:square )?key width",
    "face width": r"(?:both )?(?:(?:gear|axial) )?face widths?",
    "backlash": r"(?:gear |mesh )?backlash(?: at the pitch circle)?",
    "clearance": r"(?:fit )?(?:clearance|gap)",
    "total clearance": r"(?:total|overall|diametral) (?:fit )?(?:clearance|gap)",
}
_LOCATION = {
    "backlash": r"(?: (?:in the mesh|at the mesh|between the teeth|at the pitch circle))?",
    "module": r"(?: (?:for the teeth|throughout))?",
    "clearance": r"(?: (?:on|for|in) (?:the |each )?fits?)?",
}
_SIMPLE = tuple(
    (
        axis,
        re.compile(
            rf"(?:{noun}{_LINK} (?P<right>{_LENGTH})|(?P<left>{_LENGTH}) (?:of |for )?{noun})"
            + _LOCATION.get(axis.removeprefix("total "), ""),
            re.I,
        ),
    )
    for axis, noun in _NOUN.items()
)
_BODY = {
    "shaft diameter": (r"(?:keyed )?shafts?", r"(?:in )?diameter"),
    "key width": (r"(?:(?:square|shaft) )?keys?", r"(?:wide|across)"),
    "face width": (r"(?:gear )?faces?", r"wide"),
}
_SHAPED = tuple(
    (
        axis,
        re.compile(
            rf"(?:(?:each |both |the two )?{body} (?:are |is |measure |measures |measuring |should be |must be |shall be |of )?({_LENGTH}) {unit}"
            rf"|({_LENGTH}) {unit} {body}"
            + (r"(?: (?:to|on) each shaft)?" if axis == "key width" else "")
            + ")",
            re.I,
        ),
    )
    for axis, (body, unit) in _BODY.items()
)
# Only fit clearance may take the suffix "in total".
_TOTAL = re.compile(
    rf"(?:(?:fit )?(?:gap|clearance){_LINK} ({_LENGTH})|({_LENGTH}) (?:of )?(?:fit )?(?:gap|clearance)) in total",
    re.I,
)
_RELATION = re.compile(
    rf"({expressions._AXIS}) (?:to |should |shall |must |always )?(?:match|matches|equal|equals|track|follow|is equal to|is) ({expressions._RHS})",
    re.I,
)
_OFFSET = re.compile(
    rf"({expressions._AXIS}){_LINK} ({_LENGTH}) (greater than|more than|larger than|above|less than|smaller than|below) (?:the )?({expressions._AXIS})",
    re.I,
)


def _literal(body):
    for axis, rule in (*_SIMPLE, *_SHAPED, ("total clearance", _TOTAL)):
        if m := rule.fullmatch(body):
            (length,) = filter(None, m.groups())
            return f"{axis} {length}"
    if m := _RELATION.fullmatch(body):
        return expressions._shared_clause(f"{m[1]} equals {m[2]}")
    if m := _OFFSET.fullmatch(body):
        op = "minus" if m[3].lower() in {"less than", "smaller than", "below"} else "plus"
        return f"{m[1]} equals {m[4]} {op} {m[2]}"
    raise ValueError("unconsumed measurement")


def _measure(text):
    # The request verb is distinct from a measurement owner ("fit"
    # can be a verb or part of the clearance label). Try both complete
    # phrases and reject any disagreement between the interpretations.
    text = re.sub(
        r"^(?:the )?(?:drawing|print|sketch) (?:calls for|specifies|shows) ", "", text, flags=re.I
    )
    readings = set()
    for prefix, targets in ((_PREFIX, None), *_ATTRIBUTED):
        if not (intro := prefix.match(text)):
            continue
        try:
            result = _literal(text[intro.end() :])
        except FAIL:
            continue
        if not targets or result.lower().startswith(targets):
            readings.add(result)
    (value,) = readings
    return value


def shared(text):
    """All valid clause partitions must give the same sequence of terms."""
    require(not transmission.veto(text))
    # An object heading can introduce a measurement. It must end
    # before the measurement, which still needs its own complete parse.
    for sep in re.finditer(r" (?:with|on|using) ", text, re.I):
        if _HEADING.fullmatch(text[: sep.start()]):
            text = text[sep.end() :]
            break
    candidates = set()
    for parts in ([text], re.split(r",? (?:and|with) |, ", text, flags=re.I)):
        if len(parts) > 6:
            continue
        try:
            candidates.add(tuple(_measure(part) for part in parts))
        except FAIL:
            continue
    (terms,) = candidates
    return " and ".join(terms)
