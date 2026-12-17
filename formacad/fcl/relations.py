"""Read one complete length equation. No draft values or inferred endpoints."""

import re
from fractions import Fraction
from functools import lru_cache

from .evidence_check import decimal
from .spec import FIELDS, NUM, UNITS, expr


def _owned(owner, measure, prep="of"):
    """Keep the owner attached, including possessives and postposed owners."""
    return rf"(?:{owner})(?:'s)? (?:{measure})|(?:{measure}) (?:{prep}) (?:the )?(?:{owner})"


_OD = r"od|(?:(?:outer|outside|exterior|external) )?diameter"

_STOCK = r"stock|plate|blank|slab"

_CUT = r"(?:top )?(?:blind )?(?:pocket|recess)"

_COMMON = r"(?:(?:common|shared) )?"

_FIT = r"(?:bore and keyway|bores and keyways)"

_WALL = r"(?:radial )?(?:side )?wall(?: thickness)?"

_NAMES = dict(
    shaft="shaft diameter",
    seat="journal diameter",
    hub="hub outside diameter",
    bore="bore diameter",
    face="gear face width",
    gap="total clearance",
    key="square key size",
    backlash="total circular backlash",
    module="gear module",
    length="plate length",
    width="plate width",
    thickness="plate thickness",
    depth="pocket depth",
    diameter="pocket diameter",
    height="overall height",
    lower="lower radial wall",
    upper="upper radial wall",
    wall="radial wall thickness",
    floor="floor thickness",
    amplitude="radial amplitude",
    relief="radial relief",
    swell="radial swell",
    **{k: k + " diameter" for k in ("foot", "waist", "shoulder", "mouth")},
)


def _patterns(f):
    shaft = "shaft|axle|arbo[u]?r"
    if f == "spindle":
        shaft = r"(?:main )?(?:shaft|spindle(?: shaft)?)"
    else:
        shaft = rf"{_COMMON}(?:{shaft})|each (?:{shaft})|both shafts"
    patterns = dict(
        shaft=_owned(shaft, _OD),
        seat=_owned(
            r"(?:(?:each|common|shared) )?(?:bearing )?(?:journal|seat)|(?:both )?(?:bearing )?(?:journals|seats)",
            _OD,
        ),
        hub=_owned("hub", _OD) + r"|(?:outer|outside) hub diameter",
        bore=_owned(
            rf"{_COMMON}(?:gear |wheel )?bore|each (?:gear )?bore|both bores",
            "diameter",
        ),
        module=rf"{_COMMON}(?:gear )?module",
        face=(
            _owned("hub", "(?:axial )?width") + "|axial hub width|axial width"
            if f == "spindle"
            else rf"face width of (?:each gear|both gears)|{_COMMON}(?:gear |wheel )?(?:axial )?face width|width of the gear face"
        ),
        backlash=r"(?:total )?(?:(?:circular|tangential|circumferential) )?backlash",
        key=_owned(rf"{_COMMON}(?:square )?key|each square key", "size|side(?: length)?"),
        gap=rf"(?:common |shared )?(?:total )?(?:diametral |diametrical )?(?:{_FIT} )?clearance(?: for (?:both )?(?:the )?{_FIT})?",
        depth=_owned(_CUT, "depth") + "|depth",
        diameter=_owned(_CUT, "diameter"),
        height=_owned("body|vessel|" + f, "(?:overall )?height") + "|(?:overall |total )?height",
        floor=_owned("floor|base|bottom", "thickness") + "|floor",
        wall=_WALL,
        amplitude="(?:radial )?(?:flute )?amplitude|flute radial amplitude",
        swell="(?:mid height )?radial (?:swell|bulge)|(?:swell|bulge) at mid height",
        relief="(?:radial )?(?:rib )?relief|rib radial relief",
    )
    for k, axis in zip(("length", "width", "thickness"), "xyz"):
        patterns[k] = _owned(_STOCK, k) + rf"|{axis} {k}|{k}(?: (?:along|in) {axis})?"
    for k, owner in (
        ("foot", "foot|base"),
        ("mouth", "mouth|rim|lip"),
        ("waist", "waist"),
        ("shoulder", "shoulder"),
    ):
        patterns[k] = _owned(owner, _OD, "of|at") + rf"|(?:outside|outer) (?:{owner}) diameter"
    for k, station in (
        ("lower", "base|bottom|foot|(?:cavity )?floor"),
        ("upper", "rim|top|mouth|lip"),
    ):
        patterns[k] = rf"(?:{k}|{station}) {_WALL}|{_WALL} at (?:the )?(?:{station})"
    return patterns


def _plain(s):
    s = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", s.lower().replace("’", "'"))
    return " ".join(s.split())


@lru_cache(maxsize=len(FIELDS))
def _labels(f):
    patterns = _patterns(f)
    return {
        k: re.compile(rf"(?:the |that )?(?:{patterns[k]})(?=$|[ ,])")
        for k in FIELDS[f]
        if UNITS[k] == "mm"
    }


def field_name(family, noun_phrase):
    """Match an entire measurement label, without stripping unknown qualifiers."""
    if family not in FIELDS:
        return None
    s = _plain(noun_phrase)
    hits = [k for k, rx in _labels(family).items() if rx.fullmatch(s)]
    return hits[0] if len(hits) == 1 else None


def _slots(family, s):
    """Replace two maximal labels with @. All other words must fit a production."""
    fields, words = [], []
    while s:
        hits = [(m.end(), k) for k, rx in _labels(family).items() if (m := rx.match(s))]
        if hits:
            end, k = max(hits)
            if len(fields) == 2 or sum(n == end for n, _ in hits) > 1:
                return None
            fields.append(k)
            words.append("@")
            s = s[end:].lstrip()
        else:
            word, _, s = s.partition(" ")
            words.append(word)
    if len(set(fields)) == 2:
        return fields, " ".join(words)


_Q = rf"(?P<n>{NUM})\s*(?P<u>mm|cm|(?:milli|centi)met(?:er|re)s?)"

_BY = r"(?:(?:must|should|shall|will) )?(?:always )?"

_BE = (
    _BY
    + r"(?:(?:is|be|stay|stays|remain|remains|at|to|is to be|to be|is set to|equal to|equals?|from|follows?|by taking) )?(?:always )?(?:exactly )?"
)

_POS = "larger|greater|bigger|wider|longer|thicker|taller|deeper|more"

_NEG = "smaller|narrower|shorter|thinner|shallower|less"

_HALF = r"(?:a |one )?half(?: of)?"

_TWICE = r"twice|double|(?:two|2) times"

_EQUAL = (
    r"equal to|the same as|identical to|linked to|tied to|the same (?:diameter|width|thickness) as"
)

_VERB = r"equals?|matches?|follows?|tracks?|mirrors?"

_RULES = (
    (rf"@ {_BY}(?:to )?(?:{_VERB}) @", ""),
    (
        rf"@ {_BY}(?:(?:is|be|stay|remain|to|is to be) )?(?:exactly )?(?:{_EQUAL}|as (?:wide|thick|long|deep|tall) as) @",
        "",
    ),
    (r"(?:match|link|tie) @ to @", ""),
    (r"copy @ (?:from|off) @", ""),
    (rf"@ {_BY}(?:is |be )?(?:short|shy) of @ by {_Q}", "-"),
    (rf"@ {_BY}(?:to )?(?:exceed|exceeds|surpass|surpasses) @ by {_Q}", "+"),
    (rf"@ {_BY}(?:falls?|comes?|stays?) (?:short|shy) of @ by {_Q}", "-"),
    (rf"@ {_BE}(?:{_POS}) than @ by {_Q}", "+"),
    (rf"@ {_BE}(?:{_NEG}) than @ by {_Q}", "-"),
    (rf"@ {_BE}{_Q} (?:(?:{_POS})(?: in diameter)? than|above|over|beyond) @", "+"),
    (
        rf"@ {_BE}{_Q} (?:(?:{_NEG})(?: in diameter)? than|below|under|shy of|short of) @",
        "-",
    ),
    (rf"@ {_BE}@ (?:plus|increased by) {_Q}", "+"),
    (rf"@ {_BE}{_Q} plus @", "+"),
    (rf"@ {_BE}@ (?:minus|less|reduced by|decreased by) {_Q}", "-"),
    (
        rf"@ {_BE}(?:{_TWICE})(?: as (?:wide|thick|long|deep|tall) as| the size of)? @",
        "*2",
    ),
    (rf"@ {_BE}{_HALF}(?: as (?:wide|thick|long|deep|tall) as| the size of)? @", "/2"),
    (rf"@ {_BE}@ (?:doubled|(?:multiplied by|times) (?:2|two))", "*2"),
    (rf"@ {_BE}@ (?:halved|divided by (?:2|two))", "/2"),
    (rf"(?:for @ (?:, )?add|@ by adding) {_Q} to @", "+"),
    (rf"(?:for @ (?:, )?subtract|@ by subtracting) {_Q} from @", "-"),
)

_RESULT = r"(?:for|as|to (?:obtain|get|give|set|calculate|define|determine)) @"

_REVERSED = (
    (rf"add {_Q} to @ {_RESULT}", "+"),
    (rf"subtract {_Q} from @ {_RESULT}", "-"),
    (rf"(?:use )?@ (?:plus|increased by) {_Q} {_RESULT}", "+"),
    (rf"(?:use )?@ (?:minus|reduced by) {_Q} {_RESULT}", "-"),
    (rf"use @ divided by (?:2|two) {_RESULT}", "/2"),
    (rf"use @ (?:multiplied by|times) (?:2|two) {_RESULT}", "*2"),
    (rf"(?:use )?(?:{_TWICE}) @ {_RESULT}", "*2"),
    (rf"(?:use )?(?:{_HALF}|halve) @ {_RESULT}", "/2"),
    (r"use @ (?:for|as) @", ""),
    (r"copy @ (?:to|into) @", ""),
)

_DIAMETERS = {
    "diameter",
    "shaft",
    "bore",
    "hub",
    "seat",
    "foot",
    "mouth",
    "waist",
    "shoulder",
}

_THICKNESSES = {"thickness", "upper", "lower", "wall", "floor"}


def _compatible(a, b, phrase):
    # A comparative can itself supply a measurement type. It may not
    # silently turn a profile height into a diameter or an axial width.
    pair = {a, b}
    if "diameter" in phrase and not pair <= _DIAMETERS:
        return False
    if "same thickness" in phrase:
        return pair <= _THICKNESSES
    if "same width" in phrase:
        return pair <= {"width", "face"}
    for cue, fields in (
        ("tall", {"height"}),
        ("deep|shallow", {"depth"}),
        ("thick|thin", _THICKNESSES | _DIAMETERS),
        ("wide|narrow", _DIAMETERS | {"width", "face"}),
        ("long", {"length", "height"}),
    ):
        if re.search(cue, phrase) and a not in fields:
            return False
    return True


def parse_edge(family, quote):
    """Return (target, expression, proof clause), or abstain on any unmatched text."""
    if (
        family not in FIELDS
        or len(quote) > 512
        or re.search(
            r"[^a-zA-Z0-9 ,.'’\t-]|(?<![A-Za-z])(?:MM|Mm|mM|Cm|cM|CM)(?![A-Za-z])",
            quote,
        )
    ):
        return None
    s = _plain(quote).removesuffix(".")
    s = re.sub(
        r"^(?:please )?(?:always )?(?:(?:set|make|keep|hold|let|derive|calculate|compute) )?(?:always )?",
        "",
        s,
    )
    s = re.sub(r" (?:on edits|when resized|when edited|as it changes|at all times)$", "", s)
    if family == "spindle" and re.search(r"\bhub(?:'s)? (?:axial )?width\b", s):
        s = re.sub(r"\bits (?:outside diameter|od)$", "hub od", s)
    slots = _slots(family, s)
    if not slots:
        return None
    (a, b), phrase = slots
    if not _compatible(a, b, phrase):
        return None
    for rules, child, parent in ((_RULES, a, b), (_REVERSED, b, a)):
        for rx, op in rules:
            if not (match := re.fullmatch(rx, phrase)):
                continue

            def label(k):
                return "hub axial width" if k == "face" and family == "spindle" else _NAMES[k]

            if op in ("+", "-"):
                n, u = match.group("n", "u")
                cm = u.startswith("c")
                mm = decimal(Fraction(n) * (10 if cm else 1))
                try:
                    value = expr(child, parent + op + mm)
                except ValueError:
                    return None
                word = "plus" if op == "+" else "minus"
                proof = f"{label(parent)} {word} {n} {'cm' if cm else 'mm'}"
            else:
                value = parent + op
                word = {"": "equal to", "*2": "twice", "/2": "half"}[op]
                proof = f"{word} {label(parent)}"
            return child, value, f"{label(child)} is {proof}"
    return None
