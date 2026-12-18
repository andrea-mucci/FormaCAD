"""Resolve a gear-pair's roles before interpreting any lengths.

Never label the smaller gear as the input. The two possible assignments can
share every fit and the same centre distance yet have different speed ratios.
"""

import re
from dataclasses import dataclass

from . import cited_math, dimensions, features, frame_math
from .spec import FIELDS, NUM, expr, require

_INPUT = r"driver|input|driving"
_OUTPUT = r"driven|output|follower"
_ROLE = rf"(?:{_INPUT}|{_OUTPUT})(?:[- ](?:spur )?(?:gear|wheel|pinion|gearwheel))?"
_NUMBER = r"(?<![.\w+-])\d{1,6}(?![.\d])"
_ROLES = ("driver", "driven")
# These are shared dimensions. A setting on one member alone is insufficient.
_ONE = re.compile(
    rf"\b(?:{_ROLE}|one|left|right|front|rear|first|second|motor|auxiliary|idler|spare)"
    r"(?:['’]s)?[- ]+(?:(?:gear|wheel|side|end|bearing|main|square|gearbox|axial)[- ]+)*"
    r"(?:shafts?|axles?|arbors?|keys?|bores?|face|keyways?)\b|"
    rf"\b(?:face width|shaft diameter|key width|bore diameter) (?:of|for|on) (?:the )?{_ROLE}\b",
    re.I,
)
_FOREIGN = re.compile(
    r"\b(?:idlers?|idler gear|intermediate|auxiliary|countershaft|jackshaft|stub|"
    r"pulley|collar|sprocket|dummy|motor shaft|housing|housing bore|coupler|coupling|"
    r"fixture|shim|reference part|spare|replacement|flange|flywheel|bush(?:ing)?|"
    r"mandrel|arbor press|backup|pinion shaft|other (?:shaft|key)|"
    r"bearing (?:bore|shaft|diameter|gap|clearance|width)|(?:retaining )?clip (?:gap|width))\b",
    re.I,
)
_UNCERTAIN = re.compile(
    r"\b(?:unclear|unassigned|unsure|unknown|either|or|unspecified|unallocated|"
    r"unlabelled|unlabeled|undecided|ambiguous|unidentified|not|tbd|maybe|which|"
    r"ignore|swap|switch|reverse|exchange|discard|omit|cancel|retract|reassign|wrong|exclude|instead|unless|"
    r"per side|each side|per flank|one side|alone|only|radial (?:fit )?(?:clearance|gap))\b|[?]",
    re.I,
)


_INCOMPATIBLE = re.compile(
    r"\b(?:rpm|rps|rev(?:olutions?)? per|degrees?|ratio|hertz|hz|torque|watts?|speed|"
    r"shaft length|key length|key height|key diameter|key depth|keyway width|"
    r"(?:shaft|bore|axle)s? (?:width|height|thickness)|square (?:shafts?|bores?)|"
    r"(?:shaft|axle|bore)s?[^,;]{0,40}\b(?:mm|cm) (?:square|wide|thick|long)|"
    r"(?:key|face)s?[^,;]{0,40}\b(?:mm|cm) in diameter)\b|°",
    re.I,
)


def unsafe(sentence):
    return any(rx.search(sentence) for rx in (_ONE, _FOREIGN, _UNCERTAIN, _INCOMPATIBLE))


def _count_context(s):
    return re.search(
        r"\btooth (?:counts?|numbers?)\b|\d+[- ]*(?:tooth|teeth)\b|\bteeth (?:of |are |[:=] *)?\d",
        s,
    )


@dataclass(frozen=True)
class Pair:
    values: tuple[str, str]
    ordered: bool

    def bindings(self):
        require(self.ordered)
        return dict(zip(_ROLES, self.values, strict=True))


def _role(name):
    return "driver" if re.match(rf"(?:{_INPUT})\b", name) else "driven"


def teeth(sentence):
    """Match two labelled clauses or an explicit positional construction.

    A pair without ownership evidence is only a potential question. Exclude
    ranges, alternatives, other numbers and modifiers that might select a side.
    """
    s = " ".join(sentence.lower().replace("–", "-").split())
    if not re.search(r"\b(?:teeth|tooth)\b", s) or len(s) > 768:
        return
    numbers = re.findall(_NUMBER, s)
    if len(numbers) != 2 or not all(n.isdigit() and n.isascii() and int(n) > 0 for n in numbers):
        return
    if len(re.findall(r"\d+", s)) != 2 or re.search(
        r"\b(?:teeth|tooth) (?:pitch|width|profile|module|thickness|face)\b", s
    ):
        return
    values = tuple(expr("driver", n) for n in numbers)
    roles = list(re.finditer(rf"\b{_ROLE}\b", s))
    positions = list(re.finditer(_NUMBER, s))
    if re.search(
        r"\b(?:mm|cm|inches?|deg|ratio|between|through|at least|minimum|maximum|"
        r"about|approximately|under|over|per|times|plus|minus|fewer|more|less|"
        r"range|instead|rejected|avoid|except|from|up to|no more|no less|option)\b|[<>=~±×*%]|\d+\s*(?:-|to)\s*\d+",
        s,
    ):
        return
    if (
        _ONE.search(s)
        or _FOREIGN.search(s)
        or _INCOMPATIBLE.search(s)
        or not _count_context(s)
        or re.search(
            r"\d\s*(?:mm|cm|m|in|deg|inch|rpm|%)\b|\b(?:or|may|might|if|without|omit|swap|reverse|switch|discard|cancel|ignore|around|roughly|proposed|possible|estimated|exclude|single|optional|unconfirmed|awaiting|up to)\b",
            s,
        )
    ):
        return
    unallocated = bool(
        re.search(
            r"\b(?:unassigned|unordered|unallocated|unlabe(?:ll|l)ed|either order|no (?:set |particular )?order|"
            r"unspecified|undecided|unknown|unclear|which|not (?:yet )?(?:assigned|specified|decided|set|known))\b",
            s,
        )
    )
    if (
        len(roles) == 2
        and not unallocated
        and not unsafe(s)
        and not cited_math.non_nominal(s)
        and not dimensions._qualified(s)
    ):
        keys = [_role(r[0]) for r in roles]
        # Check that the *order* is actually specified. Mentioning two
        # owners before an unqualified list is insufficient.
        alternating = (
            roles[0].end() <= positions[0].start() < roles[1].start() < positions[1].start()
            or positions[0].end() <= roles[0].start() < positions[1].start() < roles[1].start()
        )
        if (
            keys[0] != keys[1]
            and re.search(r"\b(?:respectively|in that order|in this order)\b", s)
            and not alternating
        ):
            if roles[1].end() <= positions[0].start() or positions[1].end() <= roles[0].start():
                return Pair(values if keys[0] == "driver" else values[::-1], True)
    if values[0] == values[1] or re.search(
        r"\b(?:respectively|smaller|bigger|larger|higher|lower|first|last|former|latter|alternatives?|pending|tentative|provisional|should one)\b",
        s,
    ):
        return
    if (
        re.search(
            r"\b(?:or|either|not|no|to|might|estimated|roughly|if|probably|nominee|one of|proposed|possible)\b|[?]",
            s,
        )
        and not unallocated
    ):
        return
    if not re.search(r"\b(?:and|other|each)\b|[,/&]", s):
        return
    if not roles and re.search(
        r"\b(?:pinion|motor|runs?|drives?|driving|meshes with|backdrives?)\b", s
    ):
        return
    if not roles or (unallocated and not re.search(r"\b(?:except|ignore|rejected)\b", s)):
        return Pair(values, False)
    if (
        len(roles) == 2
        and _role(roles[0][0]) != _role(roles[1][0])
        and (roles[1].end() <= positions[0].start() or positions[1].end() <= roles[0].start())
    ):
        return Pair(values, False)


_NOUN = {
    "driver": rf"(?:{_INPUT})(?: (?:spur )?(?:gear|wheel|gearwheel|member|pinion))?(?: tooth count| teeth)?",
    "driven": rf"(?:{_OUTPUT})(?: (?:spur )?(?:gear|wheel|gearwheel|member))?(?: tooth count| teeth)?",
    "module": r"(?:(?:common|gear|tooth|normal|shared|spur) )*module",
    "face": r"(?:(?:common|shared|gear|axial|tooth) )*(?:face(?: widths?)?|axial width)",
    "shaft": r"(?:common |shared |main |parallel )?(?:shafts?|axles?|arbo[u]?rs?)(?: (?:outside )?(?:od|dia|diameters?))?",
    "key": r"(?:(?:common|shared|square) )*keys?(?: (?:cross section|section))?(?: (?:widths?|sizes?|sides?(?: length)?))?",
    "gap": r"(?:(?:common|running|fit|shared|total|diametral|diametrical|assembly|fitting) )*(?:clearance|gap)",
    "backlash": r"(?:(?:circular|tangential|mesh|shared|total|tooth|gear|pitch) )*backlash",
    "bore": r"(?:(?:gear|shared|common) )*bores?(?: (?:diameters?|id))?",
}
_LABELS = re.compile(r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _NOUN.items()) + r")\b")
_TOTAL = re.compile(r"\b(?:total|diametral|diametrical)\b")
_LENGTH = rf"{NUM} (?:mm|cm)"


def _reading(family, index, phrase, shared_total, count_context):
    names = list(_LABELS.finditer(phrase))
    require(1 <= len(names) <= 2)
    keys = [m.lastgroup for m in names]
    require(set(keys) <= set(FIELDS[family]) and len(set(keys)) == len(keys))
    pattern = _LABELS.sub("@", phrase)
    pattern = re.sub(r"\b(?:the|its|both|this|each|a|an|two) (?=@)", "", pattern)
    pattern = re.sub(r"^(?:and |then |with |using )", "", pattern)
    pattern = re.sub(
        r"^(?:let|scale|allowing|plan on|cut|fit|machine|mount|assign|run|select|specify|adopt|give|leave|hold|use|allow|choose|set|keep|we want|i want|i need|i'd like) (?:an? |the )?",
        "",
        pattern,
    )
    pattern = re.sub(r"^(?:an? |the )", "", pattern)
    pattern = re.sub(r"^(?:drive|derive) @ from ", "@ = ", pattern)
    pattern = re.sub(
        r"^@ (?:always )?(?:follow|track|match|equals?) @(?: exactly)?$", "@ = @", pattern
    )
    pattern = re.sub(r"^@ (?:has|have) (?:an? )?(@|[0-9.]+ (?:mm|cm))$", r"@ \1", pattern)
    pattern = re.sub(r"^@ for (?:the )?fits (is|of) ", "@ ", pattern)
    pattern = re.sub(r"^match @ to @$", "@ = @", pattern)
    pattern = re.sub(
        r"^@ (?:is |should |shall |must |to )?(?:be |stay |remain |track |follow |set |held )?(?:to |at |as )?(?=(?:half|twice|double|@|[0-9]))",
        "@ ",
        pattern,
    )
    if pattern.endswith(("in width", "wide")):
        require(keys[0] in ("face", "key"))
    if pattern.endswith("in diameter"):
        require(keys[0] in ("bore", "shaft"))
    if pattern.endswith("square"):
        require(keys[0] == "key")
    pattern = re.sub(
        r"^@ (?:is |are |has |have |of |to |with )?(?:a |an )?("
        + _LENGTH
        + r") (?:in diameter|in width|wide|square)$",
        r"@ \1",
        pattern,
    )
    pattern = re.sub(
        r"^@ (?:is |to |at )?("
        + _LENGTH
        + r") (above|below|over|under|wider than|narrower than|more than|less than|larger than|smaller than|greater than) @$",
        lambda m: (
            "@ = @ "
            + (
                "-"
                if m[2] in ("below", "under", "narrower than", "less than", "smaller than")
                else "+"
            )
            + " "
            + m[1]
        ),
        pattern,
    )
    pattern = re.sub(r"^@ @ (plus|minus|[+-]) ", r"@ = @ \1 ", pattern)
    pattern = re.sub(
        r"^@ (?:is |to )?(half|twice|double) (?:of )?@(?: value)?$", r"@ is \1 @", pattern
    )
    if len(keys) == 1 and keys[0] in _ROLES:
        require(count_context or re.search(r"\b(?:teeth|tooth|count)\b", phrase))
        pattern = re.sub(r"^(\d+) (?:tooth|teeth)(?: on| for| to)? @$", r"\1 @", pattern)
        pattern = re.sub(r"^@ (?:gets|carries|takes|runs|uses|needs|with) ", "@ ", pattern)
    frame = features._frame(index, pattern, [(k,) for k in keys])
    require(frame)
    if "gap" in keys:
        # Only a link *from* a separately defined diametral fit may
        # abbreviate the source. Never convert a bare target implicitly.
        label = names[keys.index("gap")][0]
        require(_TOTAL.search(label) or (frame.sources == ("gap",) and shared_total))
    terms = frame_math.interpret(features._prepare(family, frame))
    require(len(terms) == 1)
    return frame.target, terms[0]


def assignments(family, span, shared_total=False):
    """Consume every assignment in a sentence or defer it in full."""
    raw = span.quote
    require(len(raw) <= 768 and not re.search(r"[@#]|\d,\d", raw) and not unsafe(raw))
    s = features._normalize(family, raw)
    s = re.sub(r"\bfinished (?=(?:shaft|bore) diameter)", "", s)
    s = re.sub(r"\b(?:mesh )?backlash (?:at|around|on) (?:the )?pitch circle\b", "backlash", s)
    s = re.sub(
        r"\b(?:diametral|total) (?:fit )?(?:gap|clearance) (?:for|on|at|across) (?:the )?(?:bores? and keyways?|fits)\b",
        "total fit clearance",
        s,
    )
    s = re.sub(
        r"\b(?:both |each )?shafts? (?:have|has) (?:an? )?(?:common )?diameter(?: of)?\b",
        "shaft diameter",
        s,
    )
    s = re.sub(
        r"\b(shaft|bore|key|face|module|backlash|gap) (?:is |are )?(?:set|fixed|held) (?:to|at) ",
        "\\1 ",
        s,
    )
    s = re.sub(
        r"\b(?:teeth|tooth count) (?:on |for )?(?:the )?(" + _ROLE + r")\b", r"\1 tooth count", s
    )
    s = re.sub(r"\b(" + _ROLE + r") (?:has|takes|carries|gets) (\d+) teeth\b", r"\1 \2 teeth", s)
    s = re.sub(
        r"^(?:(?:for|in|build|create|make|specify|design|draw|give me|set up) )?(?:(?:the|a|this|my|compact|keyed|spur|bench|external) )*(?:transmission|gears|gear pair)(?: model| assembly)? (?:, |: )?(?:with |using |use |has )?",
        "",
        s,
    )
    s = re.sub(r"\b(?:diameter|od) of (?:the )?(?:both )?(shafts?|bores?)\b", r"\1 diameter", s)
    s = re.sub(
        r"\b(?:total|diametral) (?:bores? (?:and|&) keyways?) (?:fit )?(?:gap|clearance)\b",
        "total fit clearance",
        s,
    )
    s = re.sub(
        r"\b(?:total )?(?:gap|clearance) (?:on |for )?(?:the )?(?:bore and keyway) diametrally\b",
        "diametral gap",
        s,
    )
    s = re.sub(r"\btooth count of (?:the )?(" + _ROLE + r")\b", r"\1 tooth count", s)
    if dimensions._qualified(raw) or cited_math.non_nominal(raw):
        # Directional offsets have an explicit length and source.
        safe = re.sub(
            r"(\d+(?:\.\d+)?\s*(?:mm|cm)) (?:over|under|above|below|more than|less than) ",
            r"\1 plus ",
            raw,
            flags=re.I,
        )
        require(not dimensions._qualified(safe) and not cited_math.non_nominal(safe))
    parts = re.split(
        r" , (?:and |with |then )?| (?:and|&|then|plus also) | (?<=teeth )(?:drives|meshes with|turns) ",
        s,
    )
    result = {}
    for part in parts:
        key, term = _reading(
            family, span.index, part, shared_total, bool(re.search(r"\b(?:tooth|teeth)\b", s))
        )
        require(key not in result)
        result[key] = term
    return result
