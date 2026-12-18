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
_LOCATION = (
    r"(?:the )?(?:both |every |each |all )?(?:gear )?bores?(?: diameters?)? (?:and|&) "
    r"(?:the )?(?:both |each |every |all )?keyways?(?: widths?)?"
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
    r"\b(?:bearings?|hubs?|clips?|journals?|clutches?|sprockets?|retainers?|ratchets?|cogs? on|rack|pump|belt|pulleys?|washers?|brackets?|seals?|sleeves?|"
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
    if (
        re.search(r"\b(?:bores?|keyways?)\b", s)
        and not _FIT.search(s)
        and not slots._TOTAL.search(s)
    ):
        return True
    pair = slots.teeth(raw)
    if re.search(r"\bnot\b", s) and not pair:
        return True
    if pair and not pair_context(raw):
        return True
    # A role with a shared length must be separated by a complete,
    # explicit tooth clause. A label clipped by a locator never suffices.
    if _ROLE.search(s) and _SHARED.search(s):
        for part in re.split(r",\s*|\s+(?:and|with)\s+", s):
            if _ROLE.search(part) and (
                _SHARED.search(part) or not re.search(r"\b(?:teeth|tooth)\b", part)
            ):
                return True
    if re.search(r"\b(?:drives|turns|rotates|powers)\b", s):
        names = [slots._role(m[0]) for m in _ROLE.finditer(s)]
        if names != list(ROLES):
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
    s = re.sub(r"^module m (?=[=:])", "module ", s)
    s = re.sub(r"(?<=mm) / side\b|(?<=cm) / side\b", " per side", s)
    s = re.sub(r"^(?:common |shared )?fit (?=[:=])", "fit clearance ", s)
    s = re.sub(r"^(?:the )?" + _LOCATION + r" (?:fit )?(?:gap|clearance)\b", "fit clearance", s)
    s = re.sub(r"^(clearance|gap) , " + _LOCATION + r" (?=[:=])", r"\1 ", s)
    s = re.sub(r"\b(?:shaft|axle)s? (?:ø|⌀) *", "shaft diameter ", s)
    s = re.sub(r"(?:ø|⌀) *(" + slots._LENGTH + r") shafts?\b", r"shaft diameter \1", s)
    s = re.sub(
        r"\b(?:bores? and keyways?) (?:both )?(?:use|take|require) ", "bores and keyways need ", s
    )
    s = re.sub(r"\b(?:common )?face widths? (?:for|on) both gears\b", "face width", s)
    s = re.sub(
        r"^use (" + slots._LENGTH + r") diameter stock for both shafts$", r"shaft diameter \1", s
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
    s = re.sub(r"^(?:derive|drive) (.+?) from (.+?) by dividing \2 by two$", r"\1 is half \2", s)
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
    s = re.sub(r"\b(?:both |each )?(?:gear )?(shafts?|keys?) (?:should |must )?both ", r"\1 ", s)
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


def _counts(s):
    # A complete count label licenses an elliptical second count only
    # inside the same two-role construction. No free-standing bare number.
    name = rf"(?:the )?({slots._ROLE})(?: one)?(?: tooth count)?"
    action = r"(?:= |: |with |has |is |gets |takes |carries |needs |uses |to )?"
    number = r"([1-9][0-9]{0,5})(?: (?:teeth|tooth))?"
    sep = r"(?: , (?:and )?| and | / | & | drives | turns | meshes with )"
    s = re.sub(r"^(?:use|fit|give|cut|make|set|specify|have|run) ", "", s)
    if not re.search(r"\b(?:teeth|tooth)\b", s):
        return
    for part in (name + " " + action + number, number + r" (?:on |for |to )?" + name):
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
    pair = slots.teeth(span.quote) or _counts(s)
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
