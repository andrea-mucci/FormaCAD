"""Typed evidence for shared transmission dimensions and gear roles.

Interpret one complete sentence at a time. A fit magnitude has a basis
independently of its unit. An unresolved basis never enters the CAD graph.
"""

import re
from dataclasses import dataclass, replace
from fractions import Fraction

from . import assembly_slots as slots
from . import features
from .evidence_check import decimal
from .obligations import OWNERS
from .spec import TERM, UNITS, expr, require

FAMILY = "transmission"
ROLES = ("driver", "driven")
QUANTITIES = dict(
    driver="teeth",
    driven="teeth",
    shaft="diameter",
    key="width",
    face="axial width",
    module="module",
    gap="total clearance",
    backlash="backlash",
)


@dataclass(frozen=True)
class Assignment:
    field: str
    term: str
    sentence: int
    basis: str = "nominal"

    def __post_init__(self):
        require(self.field in QUANTITIES and self.term == expr(self.field, self.term))
        require(type(self.sentence) is int and self.sentence > 0)
        if self.field == "gap":
            require(self.basis in ("total", "per_side", "unspecified"))
            require(self.basis == "total" or not TERM.fullmatch(self.term))
        else:
            require(self.basis == "nominal")
        if link := TERM.fullmatch(self.term):
            require(link[1] in QUANTITIES and link[1] != self.field)

    @property
    def value(self):
        require(self.basis != "unspecified")
        if self.basis == "per_side":
            return expr("gap", decimal(2 * Fraction(self.term)))
        return self.term

    def record(self):
        return dict(
            owner=OWNERS[FAMILY][self.field],
            quantity=QUANTITIES[self.field],
            unit=UNITS[self.field],
            basis=self.basis,
            term=self.term,
            sentence=self.sentence,
        )


# Scope is resolved before interpreting numbers. Even an otherwise valid
# assignment must not turn a single member's dimension into a shared one.
_SINGLE = re.compile(
    r"\b(?:input|output|driv(?:er|en|ing)|follower|left|right|one|first|second|motor|idler|pinion)"
    r"(?:['’]s)?(?:[- ](?:spur|gear|wheel|side|end|gearwheel|member|shaft|hub|pinion|only)){0,3}"
    r"(?:['’]s)?[- ](?:axial |square |gear |fit )?(?:face|module|clearance|gap|key|shaft|bore|keyway|diameter|width)\b"
    r"|\b(?:face|module|shaft|key|gap|clearance|keyway|backlash)(?: width| diameter)?"
    r" (?:on|of|for|at) (?:the )?(?:driver|driving|input|output|driven|follower|one|left|right|first|second|pinion)\b"
    r"|\b(?:bearing|hub|clip|journal|seal|bracket|plate|sleeve|cover|flange|shim|wheel rim|retainer)"
    r"(?:['’]s)? (?:axial |fit |gear )?(?:clearance|gap|face|width|diameter|shaft|key|module)\b",
    re.I,
)
_SIDE = re.compile(r"\b(?:per[- ]side|(?:on )?(?:each|either) side|radial(?:ly)?)\b")
_FIT = re.compile(r"\b(?:clearance|gap|fit allowance)\b")
_ARTICLE = r"(?:(?:the|both|each|every|all) )*"
_BORE = r"(?:shaft |gear )?bores?(?: diameters?)?"
_WAY = r"keyways?(?: widths?)?"
_JOIN = r" (?:and|&) (?:to |along |across )?"
_LOCATION = (
    _ARTICLE
    + "(?:"
    + "|".join(
        a + _JOIN + _ARTICLE + b for a, b in ((_BORE, _WAY), (_WAY, _BORE), ("shafts?", "keys?"))
    )
    + r")(?: fits?)?"
)


_MEMBER = re.compile(
    rf"^(?:on |for )?(?:the )?({slots._ROLE})(?:['’]s)?(?:,| (?:has|takes|needs))? "
    r"(?:an? |the )?((?:shaft diameter|shaft od|square key width|key width|face width|module)\b.*)$",
    re.I,
)


def member(span):
    """Return a single member's claim, never a shared assignment."""
    m = _MEMBER.fullmatch(" ".join(span.quote.split()))
    if not m or len(span.quote) > 768 or _UNIT.search(span.quote):
        return
    try:
        # A complete labelled axis, one literal, no owner-changing suffix.
        terms = slots.assignments(FAMILY, replace(span, quote=m[2]))
        require(len(terms) == 1)
        key, value = next(iter(terms.items()))
        require(key in {"shaft", "key", "face", "module"} and not TERM.fullmatch(value))
        return slots._role(m[1].lower()), Assignment(key, value, span.index)
    except ValueError:
        return


_UNIT = re.compile(r"(?<![a-zA-Z])(?:MM|Mm|mM|Cm|cM|CM)(?![a-zA-Z])")
_ROLE = re.compile(rf"\b{slots._ROLE}\b")
_SHARED = re.compile(
    r"\b(?:shafts?|axles?|keyways?|keys?|module|faces?|bores?|fit|clearance|gap|backlash)\b"
)
_FOREIGN = re.compile(
    r"\b(?:bearings?|hubs?|clips?|journals?|clutches?|sprockets?|retainers?|ratchets?|cogs? on|rack|belt|pulleys?|washers?|brackets?|seals?|sleeves?|"
    r"spacers?|flywheels?|fans?|fixtures?|bolts?|fasteners?|teeth per|past|had|obsolete|"
    r"foreign|historic|historical|spare|proposed|discarded|outdated|prototype only)\b"
)


# Unallocated pairs are the only place where a bare list can issue a
# question. Restrict its context rather than accepting arbitrary material
# before or after a substring containing two numbers.
_PAIR_WORDS = frozenset(
    """
a an the this for of on in as my our make draw design build need want i we have
has is are use with give put specify take set choose count counts numbers
tooth teeth driver driven follower driving input output gear gears gearwheel
gearwheels wheel wheels spur pair two keyed transmission and both one other
respectively order that either particular no unassigned unallocated unordered
unlabeled unlabelled unknown unspecified undecided unclear which goes where
it each list parts sizes assigned to yet known not decided there do roles
bench small shop inventory contains open still specify listed kit mesh needs marked selection either
using with consists of matching set spur wheels spur wheel stock design job
labels remaining match matching here can be but still at please
""".split()
)


def pair_context(raw):
    words = re.findall(r"[a-z]+", raw.lower())
    return all(w in _PAIR_WORDS for w in words) and not re.search(
        r"\b(?:not|no)\b(?! (?:yet |particular )?(?:assigned|specified|decided|set|order|known)\b)",
        raw,
        re.I,
    )


def veto(raw):
    s = " ".join(raw.lower().split())
    if (
        len(raw) > 768
        or _UNIT.search(raw)
        or _SINGLE.search(s)
        or _FOREIGN.search(s)
        or slots.prohibited_counts(s)
        or re.search(r"[@#]|\d,\d|[±≈<>~]", raw)
    ):
        return True
    if re.search(
        r"\b(?:tall|long|height|thickness|length|deep|depth|axial clearance|end play|end float|axial gap)\b",
        s,
    ):
        return True
    if re.search(r"\b(?:bores?|keyways?)\b", s) and not (
        _FIT.search(s) or slots._TOTAL.search(s) or _SIDE.search(s)
    ):
        return True
    pair = slots.teeth(raw)
    if re.search(r"\bnot\b", s) and not pair:
        return True
    if pair and not pair_context(raw):
        return True
    # Reject a detached role even if a channel clipped it away from
    # a shared dimension. Never treat a bare role as a tooth assignment.
    if _ROLE.search(s) and _SHARED.search(s):
        for part in re.split(r",\s*|\s+and\s+", s):
            if not _ROLE.search(part):
                continue
            if _SHARED.search(part) and not re.search(
                r"\b(?:shared|common|both|each gear|each shaft)\b", part
            ):
                return True
            if not re.search(r"\b(?:teeth|tooth)\b", s):
                return True
    if re.search(r"\b(?:drives|turns|rotates|powers)\b", s):
        names = [slots._role(m[0]) for m in _ROLE.finditer(s)]
        if len(names) == 2 and names != list(ROLES):
            return True
    return bool(
        re.search(
            r"\b(?:except|never|avoid|obsolete|roughly|approximately|provisional|"
            r"proposed|probably|possibly|rejected|forbidden|optional|at least|at most|"
            r"maximum|minimum|tentative|instead|ignore|draft|former|was|were)\b",
            s,
        )
    )


def _normalize(raw):
    s = features._normalize(FAMILY, raw)
    s = re.sub(r"^for (?:a |the )?(?:keyed |spur )?(?:pair|gears) ", "", s)
    s = re.sub(r"\b(?:keyed )?spur (?:gears?|pair) with (?=module|[0-9.]+ (?:mm|cm) module)", "", s)
    s = (
        re.sub(r"^(?:drive|turn|power) (.+?) with (.+)$", r"\2 drives \1", s)
        if re.search(r"\b(?:teeth|tooth)\b", s)
        else s
    )
    s = re.sub(
        r"\b(?:run |use |fit )?(?:a )?([0-9]+) tooth ("
        + slots._ROLE
        + r") against (?:a )?([0-9]+) tooth ("
        + slots._ROLE
        + r")$",
        r"\2 \1 teeth and \4 \3 teeth",
        s,
    )
    s = re.sub(r"\b(?:the )?(input|output) (?:wheel|gear) (?:has|takes|needs|gets) ", r"\1 ", s)
    s = re.sub(r"^(?:both|each) (?:gears? )?(?:at|use|take) ", "", s)
    s = re.sub(r"^(?:(?:small|keyed|spur) )+drive , ", "", s)
    s = re.sub(
        r"^(?:this |the |our )?(?:one stage |two gear |spur |keyed )*transmission (?:should have|has|needs|with) ",
        "",
        s,
    )
    s = re.sub(
        r"^for (?:the |a )?(?:test |bench |shop )?(?:gearbox|transmission) (?:mockup )?, ", "", s
    )
    s = re.sub(
        r"^(?:finish to|hob (?:both|each) at|cut the teeth to|both gears use|specify) ", "use ", s
    )
    s = re.sub(
        r"^(?:matching )?(input|output|driven|driving)(?: gear| wheel| side)? (?:, (?:also )?|calls for )",
        r"\1 ",
        s,
    )
    s = re.sub(
        r"\b(?:faces?|face widths?) (?:should |must )?(?:be |is )?as wide as ", "face width = ", s
    )
    s = re.sub(r"^finish (?:gear )?faces? to (" + slots._LENGTH + r") width\b", r"face width \1", s)
    s = re.sub(
        r"\b(?:both |each )?(?:gear )?faces? (?:should )?measure (" + slots._LENGTH + r") across\b",
        r"face width \1",
        s,
    )
    s = re.sub(
        r"\bshafts? (?:measure|are) (" + slots._LENGTH + r") across\b", r"shaft diameter \1", s
    )
    s = re.sub(r"\bshaft stock\b", "shaft diameter", s)
    s = re.sub(
        r"\b(" + slots._LENGTH + r") face across (?:each|both) gears?\b", r"face width \1", s
    )
    s = re.sub(r"\b(" + slots._LENGTH + r") wide (?:gear )?faces?\b", r"face width \1", s)
    s = re.sub(
        r"\b(?:mesh|gear mesh) (?:gets|takes) (" + slots._LENGTH + r") (?:of )?backlash\b",
        r"backlash \1",
        s,
    )
    s = re.sub(r"\b(?:keys? )?whose width\b", "key width", s)
    s = re.sub(r"\b(?:across|for|on) both wheels\b", "", s)
    s = re.sub(r"\b(?:the )?keyways? and (?:the )?bores? fits?\b", "bores and keyways", s)
    s = re.sub(r"\bon (?:the )?(" + slots._ROLE + r") cut\b", r"\1", s)
    return _relationships(s)


def _relationships(s):
    """Preserve operand order and operation before checking the typed frame."""
    s = re.sub(r"^for (?:a |the )?(?:bench |small |test )?transmission (?:, )?", "", s)
    s = re.sub(r" (?:in|on|of) (?:this|the) (?:spur )?(?:gear )?transmission\b", "", s)
    s = re.sub(r"^(?:on |for )?each side of the assembly ", "", s)
    s = re.sub(r"^start from ", "use ", s)
    s = re.sub(r"^(?:small )?keyed spur (?:set|drive|pair) (?:, |at )", "", s)
    s = re.sub(
        r"^(?:i have |use )?(?:a )?(?:pair of )?keyed shafts? , (?:of )?("
        + slots._LENGTH
        + r")(?: diameter)?",
        r"shaft diameter \1",
        s,
    )
    s = re.sub(r"^turn (?:the )?shafts? to (?:a )?diameter ", "shaft diameter ", s)
    s = re.sub(
        r"^(?:turn|finish|size) (?:the )?shafts? (?:at |to )?(?:be )?",
        "shaft diameter ",
        s,
    )
    s = re.sub(
        r"\b(?:shaft diameter|shafts?) (" + slots._LENGTH + r") (?:diameter|across)\b",
        r"shaft diameter \1",
        s,
    )
    s = re.sub(
        r"\b(?:gear )?face widths? (?:should )?(?:each )?be as wide as ",
        "face width = ",
        s,
    )
    s = re.sub(r"\b(?:should |must )?(?:each )?be (?=" + slots._LENGTH + r")", "", s)
    s = re.sub(
        r"\b(?:should )?(?:each )?exceed (.+) by (" + slots._LENGTH + r")$",
        r"= \1 + \2",
        s,
    )
    s = re.sub(
        r"^reduce (?:that |the )?(.+) by (" + slots._LENGTH + r") to get (.+)$",
        r"\3 = \1 - \2",
        s,
    )
    s = re.sub(r"^add (" + slots._LENGTH + r") to (.+) to get (.+)$", r"\3 = \2 + \1", s)
    s = re.sub(r"^for (.+?) ,? ?add (" + slots._LENGTH + r") to (.+)$", r"\1 = \3 + \2", s)
    s = re.sub(
        r"^(?:keep|use) (half|double|twice) (?:that |the )?(.+) (?:as|for) (.+)$",
        r"\3 = \1 \2",
        s,
    )
    s = re.sub(
        r"^use (?:the )?(shaft diameter|face width) as (?:the )?(shaft diameter|face width)$",
        r"\2 = \1",
        s,
    )
    s = re.sub(r"\b(?:then )?keys? (?:of |whose )?widths?\b", "key width", s)
    s = re.sub(
        r"\b(?:that|the) (?=module|face width|shaft diameter|total clearance|key width)",
        "",
        s,
    )
    s = re.sub(r"\b(?:twice as wide as|twice the width of)\b", "twice", s)
    s = re.sub(
        r"\b(?:of )?(?:the )?(?:common |shared )?(?:gear )?mesh backlash\b",
        "backlash",
        s,
    )
    s = re.sub(
        r"\b(?:both |each )?keys? (?:measure |are )?(" + slots._LENGTH + r") (?:in width|across)\b",
        r"key width \1",
        s,
    )
    s = re.sub(r"\b(?:the )?keys? (?:to |should )?(?=twice|half|double)", "key width ", s)
    s = (
        re.sub(r"\b(?:on|for) (?:each|both) (?:shaft|side)s?$", "", s)
        if not _FIT.search(s) and not _SIDE.search(s)
        else s
    )
    s = re.sub(
        r"\b(?:both )?(?:gear )?faces? (?:to |of )?(" + slots._LENGTH + r") wide\b",
        r"face width \1",
        s,
    )
    s = re.sub(r"\b(?:gear )?backlash runs\b", "backlash", s)
    s = re.sub(
        r"\b(?:allow|hold|keep|leave) (?:the )?(?:mesh )?backlash (?:to|at) ",
        "backlash ",
        s,
    )
    s = re.sub(r"\bthroughout$", "", s)
    return _labels(s)


def _labels(s):
    s = re.sub(r"^module m (?=[=:])", "module ", s)
    s = re.sub(
        r"^((?:the )?(?:input|output|driver|driven)(?: gear| wheel)?) (?:needs|requires) ",
        r"\1 ",
        s,
    )
    s = re.sub(r"(?<=mm) / side\b|(?<=cm) / side\b", " per side", s)
    s = re.sub(r"^(?:common |shared )?fit (?=[:=])", "fit clearance ", s)
    s = re.sub(r"^(?:the )?" + _LOCATION + r" (?:fit )?(?:gap|clearance)\b", "fit clearance", s)
    s = re.sub(r"^(clearance|gap) , " + _LOCATION + r" (?=[:=])", r"\1 ", s)
    s = re.sub(r"\b(?:shaft|axle)s? (?:ø|⌀) *", "shaft diameter ", s)
    s = re.sub(r"(?:ø|⌀) *(" + slots._LENGTH + r") shafts?\b", r"shaft diameter \1", s)
    s = re.sub(
        r"\b(?:bores? and keyways?) (?:both )?(?:use|take|require) ",
        "bores and keyways need ",
        s,
    )
    s = re.sub(r"\b(?:common )?face widths? (?:for|on) both gears\b", "face width", s)
    s = re.sub(
        r"^use (" + slots._LENGTH + r") diameter stock for both shafts$",
        r"shaft diameter \1",
        s,
    )
    s = re.sub(
        r"^for the shaft stock use (" + slots._LENGTH + r") diameter on both sides$",
        r"shaft diameter \1",
        s,
    )
    s = re.sub(r"^take (" + slots._LENGTH + r") off (.+) to get (.+)$", r"\3 = \2 - \1", s)
    s = re.sub(
        r"^for each shaft take (.+) and subtract (" + slots._LENGTH + r") to get its diameter$",
        r"shaft diameter = \1 - \2",
        s,
    )
    s = re.sub(
        r"^(?:derive|drive) (.+?) from (.+?) by dividing \2 by two$",
        r"\1 is half \2",
        s,
    )
    s = re.sub(r"^double (.+) to get (.+)$", r"\2 is twice \1", s)
    s = re.sub(r"^(?:tie|link) (.+) to (.+?)(?: so they always match it)?$", r"\1 = \2", s)
    s = re.sub(
        r"^(?:please )?(?:mock up|build|design) (?:the |a )?(?:keyed )?transmission (?:around|with) (?:a )?",
        "",
        s,
    )
    s = re.sub(r"^(?:for|on|in) (?:this |the |our )?(?:keyed )?transmission (?:, |: )?", "", s)
    s = re.sub(r"^(?:transmission|keyed transmission) (?:, |: )", "", s)
    s = re.sub(
        r"^(?:please )?(?:sketch|draw|design|build|make|model|i need|i want|create|lay out)"
        r" (?:a |the )?(?:small |keyed |spur )*transmission (?:with|using|having) ",
        "",
        s,
    )
    s = re.sub(
        r"\b(?:common|shared|same|matching) (?=(?:square )?(?:key|shaft|gear face|module|fit|total))",
        "",
        s,
    )
    s = re.sub(r"\b(?:both |each |the )?(?:gear )?faces?(?: widths?)?\b", "face width", s)
    s = re.sub(
        r"\b(?:both |each )?(?:gear )?(shafts?|keys?) (?:should |must )?both ",
        r"\1 ",
        s,
    )
    s = re.sub(r"\b(?:gear )?mesh backlash\b", "backlash", s)
    s = re.sub(
        r"\b(?:the |both |each )?(?:square )?keys? (?:are |is )?("
        + slots._LENGTH
        + r") (?:wide|square)\b",
        r"key width \1",
        s,
    )
    s = re.sub(r"\b(?:the )?gears (?:share|have|take) (?:a |the )?", "", s)
    s = re.sub(
        r"\b(?:the )?(?:both|each) shafts? (?:need|take|have|has) (?:a )?diameter(?: of)?\b",
        "shaft diameter",
        s,
    )
    s = re.sub(
        r"\b(?:shaft|axle)s? (?:take|takes|carry|carries|use|uses) (?:a )?key (?:whose|with a) width\b",
        "key width",
        s,
    )
    s = re.sub(r"\b(?:both|each|the) (?=(?:gear )?(?:shafts?|keys?|face width)\b)", "", s)
    s = re.sub(
        r"\b(?:the |a )?(?:shared |common )?(?:total |diametral )+(?:running |fit )?(?:clearance|gap|fit|allowance)\b",
        "total clearance",
        s,
    )
    s = re.sub(r"\b(?:the |a )?(?:shared |common )?fit allowance\b", "fit clearance", s)
    # Locations are removable only in a single fit clause. A statement
    # about the keyway width by itself says nothing about the square key.
    if len(_FIT.findall(s)) == 1 and not re.search(r"\b(?:shaft|key|face|module|teeth)\b", s):
        s = re.sub(r"^(?:for|on|at|in) " + _LOCATION + r" (?:, )?", "", s)
        s = re.sub(r"\b(?:for|on|at|in|to|across) " + _LOCATION + r"(?: alike)?(?= |$)", "", s)
        s = re.sub(
            r"^(?:give |allow )?"
            + _LOCATION
            + r" (?:get |need |share |have )?(?:the )?(?:same |shared |common )?",
            "",
            s,
        )
    s = re.sub(r"\b(?:on|for) (?:each|both) (?:of the )?gears?\b", "", s)
    s = re.sub(r"\b(?:the |that )(?=(?:total |fit )?(?:clearance|gap)\b)", "", s)
    s = re.sub(
        r"\b(?:set |make |use |let )?(?:the )?(?:diameters? of )?(?:each |both )?shafts? (?:to |at )?([0-9.]+ (?:mm|cm)) in diameter\b",
        r"shaft diameter \1",
        s,
    )
    return " ".join(s.split())


_WHEEL = r"(?:gear|wheel|gearwheel|member|one)"
_COUNT = r"([1-9][0-9]{0,5})"
_FLOW = re.compile(
    r" (?:and )?((?:is )?driven by|takes (?:its )?(?:power|drive) from|drives|drive|driving|turns?|turning) "
)


def _endpoint(s, role):
    """Match one whole power-flow endpoint and any explicit owner."""
    s = re.sub(r"^(?:(?:the|a|an|my|our|spur) )+", "", s)
    s = re.sub(r"\bspur ", "", s)
    name = rf"(?:{slots._ROLE}|motor gear|{_WHEEL})"
    for pattern in (
        rf"{_COUNT} (?:tooth|teeth)(?: {name})?",
        rf"{name} (?:has |with |of |gets )?{_COUNT} teeth",
    ):
        if match := re.fullmatch(pattern, s):
            label = _ROLE.search(s)
            require(not label or slots._role(label[0]) == role)
            require("motor gear" not in s or role == "driver")
            return match[1]
    raise ValueError("unscoped gear endpoint")


def _flow(s):
    s = re.sub(r"^(?:have|let|use|fit|cut|make|specify) (?:a |the )?", "", s)
    edges = list(_FLOW.finditer(s))
    if len(edges) != 1:
        return
    edge = edges[0]
    left, right = s[: edge.start()], s[edge.end() :]
    if " by" in edge[1] or " from" in edge[1]:
        left, right = right, left
    return slots.Pair((_endpoint(left, "driver"), _endpoint(right, "driven")), True)


def _fit(span, s):
    # Discard only a complete shared location from a fit instruction.
    # This never accepts the physical width of a keyway as a key size.
    locations = _LOCATION
    starts = (
        r"^(?:(?:set|machine|give|leave|allow|provide|use|keep|hold|specify|budget|apply|cut) )?"
    )
    s = re.sub(starts, "", s)
    s = re.sub(r"^(?:both|each) fits? (?:get|need|have) ", "", s)
    s = re.sub(r"^(" + locations + r") (?:should )?(?:each )?(?:get|need|have) ", "", s)
    s = re.sub(
        r"^(?:at |for |on |in )?"
        + locations
        + r" (?:get |need |with |have |require |use |allow |leave |each |should |the |same |a |an )*",
        "",
        s,
    )
    s = re.sub(r" (?:at|for|in|on|across|to) " + locations + r"(?: alike)?(?= |$)", "", s)
    s = re.sub(r"^(?:a |the )?", "", s)
    s = re.sub(r"\b(?:fit )?(?:gap|clearance) (?:of |at |is |to |: |= )?", "clearance ", s)
    s = re.sub(r" (?:of |for )?(?:the )?(?:fit )?(?:gap|clearance)$", " clearance", s)
    side = _SIDE.findall(s)
    total = slots._TOTAL.findall(s)
    require(not (side and total) and len(side) <= 1)
    if side:
        s = _SIDE.sub("", s)
    s = slots._TOTAL.sub("", s)
    s = " ".join(s.split())
    require(
        len(_FIT.findall(s)) == 1 or (side or total) and re.search(locations, span.quote.lower())
    )
    for pat in [
        r"(?:clearance )?(" + slots._LENGTH + r")",
        r"(" + slots._LENGTH + r") (?:of |for )?clearance",
    ]:
        if m := re.fullmatch(pat, s):
            n, unit = m[1].split()
            amount = decimal(Fraction(n) * (10 if unit == "cm" else 1))
            return Assignment(
                "gap",
                amount,
                span.index,
                "total" if total else "per_side" if side else "unspecified",
            )
    raise ValueError("unsupported fit")


def _inventory(s):
    """Read an entire list. An unordered list carries no positional ownership."""
    s = re.sub(r"^(?:use|make|cut|put|the|our) ", "", s)
    quantity = _COUNT + r" (?:tooth|teeth)"
    same = re.fullmatch(
        r"(?:a )?pair of identical "
        + quantity
        + r" (?:spur )?(?:gears|wheels)(?: , one driving the other)?",
        s,
    )
    if same:
        return slots.Pair((same[1], same[1]), True)
    if m := re.fullmatch(
        r"tooth counts in (input|output) then (input|output) order (?:are |: )?"
        + _COUNT
        + r" and "
        + _COUNT,
        s,
    ):
        require(m[1] != m[2])
        return slots.Pair((m[3], m[4]) if m[1] == "input" else (m[4], m[3]), True)
    # A trailing statement of uncertainty can remove an ordering, but
    # never an owner, count, rejection or unit.
    s = re.sub(
        r"(?: , | )(?:in no particular order|(?:driver|input|input side|order) (?:undecided|unassigned|still open|unknown)|either gear can be the input|either order)$",
        "",
        s,
    )
    s = re.sub(r"^(?:gear |wheel )?pair (?:has|needs|consists of|with) ", "", s)
    for pat in (
        r"(?:unordered )?tooth counts? (?:are |: |of )?" + _COUNT + r" and " + _COUNT,
        r"one (?:gear|wheel) (?:gets|has|takes) "
        + quantity
        + r" and (?:the )?other (?:gets |has |takes )?"
        + _COUNT
        + r"(?: teeth)?",
        r"(?:a |one )?"
        + quantity
        + r" (?:gear|wheel) and (?:a |one )?"
        + quantity
        + r" (?:gear|wheel)",
        quantity + r" on one and " + _COUNT + r"(?: teeth)? on the other",
        _COUNT + r" and " + quantity,
    ):
        if match := re.fullmatch(pat, s):
            require(match[1] != match[2])
            return slots.Pair(match.groups(), False)


def _counts(s):
    # A complete count label licenses an elliptical second count only
    # inside the same two-role construction. No free-standing bare number.
    name = rf"(?:the |my )?({slots._ROLE})(?: one)?(?: tooth count)?"
    action = r"(?:= |: |with |has |is |gets |takes |carries |needs |uses |to )?"
    number = r"([1-9][0-9]{0,5})(?: (?:teeth|tooth))?"
    sep = r"(?: , (?:and )?| and | / | & | drives | turns | meshes with | against )"
    s = re.sub(r"^(?:use|fit|give|cut|make|set|specify|have|run) ", "", s)
    if not re.search(r"\b(?:teeth|tooth)\b", s):
        return
    for part in (name + " " + action + number, number + r" (?:on |at |for |to )?" + name):
        if m := re.fullmatch(part + sep + part, s):
            a, x, b, y = m.groups()
            if a.isdigit():
                a, x, b, y = x, a, y, b
            roles = slots._role(a), slots._role(b)
            require(set(roles) == set(ROLES))
            return slots.Pair((x, y) if roles[0] == "driver" else (y, x), True)
    # Both numbers in this unordered pair have a syntactically bound unit.
    if m := re.fullmatch(
        r"(?:the )?one (?:gear|wheel) (?:has|with|needs|takes) ([0-9]+) teeth (?:, |and )(?:the )?other (?:gear |wheel )?(?:has |with |needs |takes )?([0-9]+)(?: teeth)?",
        s,
    ):
        if m[1] != m[2]:
            return slots.Pair(m.groups(), False)


def _lengths(span, s):
    """Reuse the typed expression interpreter. Preserve the basis separately."""
    side = _SIDE.findall(s)
    if side:
        require(len(side) == 1 and len(_FIT.findall(s)) == 1 and not slots._TOTAL.search(s))
        require(not re.search(r"\b(?:backlash|face|shaft|key|module|teeth|flank|bore)\b", s))
        s = " ".join(_SIDE.sub("", s).split())
    require(not slots.unsafe(s))
    terms = slots.assignments(FAMILY, replace(span, quote=s), shared_total=True)
    basis = "total"
    if "gap" in terms and terms["gap"] is None:
        # Only a single literal can create a choice. Parsing it in a
        # hypothetical total frame never settles the convention.
        require(len(_FIT.findall(s)) == 1)
        marked = re.sub(r"\b(?:fit |running )?(?:gap|clearance)\b", "total clearance", s)
        resolved = slots.assignments(FAMILY, replace(span, quote=marked), shared_total=True)
        require(terms | {"gap": resolved["gap"]} == resolved)
        terms = resolved
        basis = "per_side" if side else "unspecified"
    elif side:
        raise ValueError("unscoped side measurement")
    return [
        Assignment(k, v, span.index, basis if k == "gap" else "nominal") for k, v in terms.items()
    ]


def read(span):
    """Interpret one previously screened span, preserving its original index."""
    s = _normalize(span.quote)
    if _FIT.search(s) or _SIDE.search(s) or slots._TOTAL.search(s):
        try:
            return [_fit(span, s)], None
        except ValueError:
            pass
    pair = slots.teeth(span.quote) or _counts(s) or _inventory(s)
    if not pair and re.search(r"\b(?:teeth|tooth)\b", s):
        try:
            pair = _flow(s)
        except ValueError:
            pass
    if pair:
        if not pair.ordered:
            return [], pair
        return [Assignment(k, v, span.index) for k, v in pair.bindings().items()], None
    for phrase in dict.fromkeys((span.quote, s)):
        try:
            return _lengths(span, phrase if phrase == s else " ".join(phrase.lower().split())), None
        except ValueError:
            continue
    raise ValueError("incomplete transmission sentence")


def clauses(span):
    """Partition only fully consumed lists, with unique target fields."""
    try:
        return read(span)
    except ValueError:
        pass
    # Keep shared locations and tooth pairs intact. Only split at a new
    # independently labelled measurement. Never drop a partial sentence.
    s = _normalize(span.quote)
    parts = re.split(
        r"(?: , (?:and |with )?| and | with | at )(?=(?:the |a |an |use |give |both |common |make |set |hold |gear |mesh |total |shared |cut |keep |turn )*"
        r"(?:module|keys?|face|shaft|backlash|fit|gap|clearance|input|output|driver|driven)\b)",
        s,
    )
    require(1 < len(parts) <= 8)
    facts = []
    pairs = []
    for part in parts:
        new, pair = read(replace(span, quote=part))
        facts.extend(new)
        if pair:
            pairs.append(pair)
    require(not pairs and len({f.field for f in facts}) == len(facts))
    return facts, None
