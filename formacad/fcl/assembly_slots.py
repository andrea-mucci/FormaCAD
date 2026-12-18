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
    r"(?:bearings?|(?:retaining )?clips?|journals?|seats?) (?:axial |gear )?(?:faces?|backlash|module)|"
    r"hubs? (?:(?:axial |gear )?(?:backlash|module)|gear faces?)|"
    r"face (?:width )?(?:on|of|for) (?:the )?(?:bearings?|clips?|journals?|seats?)|"
    r"bearing (?:bore|shaft|diameter|gap|clearance|width)|(?:retaining )?clip (?:gap|width))\b",
    re.I,
)
# A spindle's face field belongs to its hub. A gear pair's face does not.
_HUB_FACE = re.compile(
    r"\b(?:hubs? (?:axial )?faces?|face (?:width )?(?:on|of|for) (?:the )?hubs?)\b", re.I
)
_UNCERTAIN = re.compile(
    r"\b(?:unclear|unassigned|unsure|unknown|either|or|unspecified|unallocated|"
    r"unlabelled|unlabeled|undecided|ambiguous|unidentified|not|tbd|maybe|which|"
    r"belongs? to|different|separate|previous|old|other line|foreign|inspection|roller|"
    r"datum|lost|missing|elsewhere|external reference|another|noted elsewhere|absent|"
    r"ignore|swap|switch|reverse|exchange|discard|omit|cancel|retract|reassign|wrong|exclude|instead|unless|"
    r"per side|each side|per flank|one side|alone|only|radial (?:fit )?(?:clearance|gap))\b|[?]",
    re.I,
)


_INCOMPATIBLE = re.compile(
    r"\b(?:rpm|rps|rev(?:olutions?)? per|degrees?|ratio|hertz|hz|torque|watts?|speed|"
    r"shaft length|key length|key height|key diameter|key depth|keyway width|"
    r"(?:shaft|bore|axle)s? (?:width|height|thickness)|square (?:shafts?|bores?)|"
    r"(?:shaft|axle|bore)s? (?:diameter )?(?:(?:is|are|should be|of|at|to|measures?) )?[0-9.]+\s*(?:mm|cm) (?:square|wide|thick|long)|"
    r"(?:key|face)s?[^,;]{0,40}\b(?:mm|cm) in diameter)\b|°",
    re.I,
)


# A keyway width can be a physical dimension or the location where
# clearance applies. Scope the whole coordinated noun phrase before
# checking individual part names. Never remove an extra measurement.
_CONSUMERS = (
    r"(?:the )?(?:both |all |each )?bores?(?: diameters?)? (?:and|&) "
    r"(?:the )?(?:both |all |each )?keyways?(?: widths?)?"
)
_FIT_LABEL = (
    r"(?:(?:shared|same|common|total|diametral|diametrical|running|fit) )*(?:clearance|gap|fit)"
)


def _fit_scope(s):
    def replace(m):
        label = m["fit"]
        if not re.search(r"\b(?:total|diametral|diametrical)\b", label):
            return m[0]
        return "total clearance" + (m["value"] or "")

    s = re.sub(
        r"\b(?P<fit>"
        + _FIT_LABEL
        + r")(?P<value> (?:of |at |is |to )?"
        + _LENGTH
        + r")? (?:for|on|at|across|in) "
        + _CONSUMERS
        + r"\b",
        replace,
        s,
    )
    return re.sub(
        r"^" + _CONSUMERS + r" (?:get|have|share|need|take) (?:the |a )?(?:same )?"
        r"(?=(?:" + _LENGTH + r" )?(?:total|diametral|diametrical) )",
        "",
        s,
    )


def unsafe(sentence, family=None):
    if family != "spindle" and _HUB_FACE.search(sentence):
        return True
    if re.fullmatch(
        r"(?:draw|build|make|create|design)(?: up)? (?:a |the )?(?:keyed )?spindle for (?:a |an |the )?[a-z]+(?:[ -][a-z]+){0,2}",
        sentence,
        re.I,
    ) and not re.search(r"\b(?:ignore|no|not|instead|only|extra|without|swap)\b", sentence, re.I):
        return False
    if re.search(r"\bkeyways?\b", sentence, re.I):
        sentence = _fit_scope(" ".join(sentence.lower().split()))
    if not re.search(r"\b(?:gap|clearance|backlash|fit|allowance)\b", sentence, re.I):
        sentence = re.sub(r"^for each side (?=use |fit |set )", "", sentence, flags=re.I)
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


_PROHIBITED = re.compile(
    r"\b(?:cannot|never|avoid|forbid(?:den)?|prohibit(?:ed)?|exclude[ds]?|"
    r"reject(?:ed)?|discard(?:ed)?|ignore[ds]?|obsolete|former(?:ly)?|previous(?:ly)?|"
    r"old|used to|were|was|without|instead|wrong|disallow(?:ed)?|invalid|"
    r"\w+n['’]t|not|no)\b"
)
_COUNT_PREFIX = re.compile(r"\b(?:tooth (?:counts?|numbers?)|teeth)\s*(?:(?:of|are|is)\s+|:\s*)?$")
_COUNT_SUFFIX = re.compile(r"^(?:\s+|-)(?:teeth|tooth)\b")


def prohibited_counts(sentence):
    """Reject negated and historical requests before reading any assignments."""
    s = " ".join(sentence.lower().replace("–", "-").split())
    if not re.search(r"\b(?:teeth|tooth)\b", s):
        return False
    # An unassigned ordering leaves two possible counts. A prohibited
    # combination gives no such choice, even if the order is also unknown.
    context = re.sub(
        r"\b(?:no (?:set |particular )?order|not (?:yet )?(?:assigned|specified|decided|set|known))\b",
        "",
        s,
    )
    return bool(_PROHIBITED.search(context))


def mixed_counts(sentence):
    """Two numbers need individual labels or a single coordinated count list.

    Elliptical roles and mixed dimension lists must use the complete clause
    parser. Never let a model snippet resolve the omitted unit.
    """
    s = " ".join(sentence.lower().replace("–", "-").split())
    positions = list(re.finditer(_NUMBER, s))
    if len(positions) != 2 or not _count_context(s):
        return False
    left, right = positions
    before, between, after = s[: left.start()], s[left.end() : right.start()], s[right.end() :]
    if re.fullmatch(r"\s*(?:,?\s+and|,|&|/)\s*", between):
        # Only a plain coordinated list can borrow a single unit.
        return not (
            _COUNT_SUFFIX.match(after)
            or (
                _COUNT_PREFIX.search(before)
                and re.match(
                    r"^(?:$|[,;]|\s+(?:respectively|in (?:this|that) order|for|on|with)\b)", after
                )
            )
        )
    return not (
        (_COUNT_SUFFIX.match(between) or _COUNT_PREFIX.search(before))
        and (_COUNT_SUFFIX.match(after) or _COUNT_PREFIX.search(between))
    )


def teeth(sentence):
    """Match two labelled clauses or an explicit positional construction.

    A pair without ownership evidence is only a potential question. Exclude
    ranges, alternatives, other numbers and modifiers that might select a side.
    """
    s = " ".join(sentence.lower().replace("–", "-").split())
    if (
        not re.search(r"\b(?:teeth|tooth)\b", s)
        or len(s) > 768
        or prohibited_counts(s)
        or mixed_counts(s)
    ):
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


# Identify shared dimensions separately from the wording of a particular
# clause. These rewrites cannot remove a number, change a sign or supply a
# missing clearance convention. Keep the original sentence for every binding.
_LOCATION = r"(?:on|at|in|for|across) (?:the )?(?:both |each )?(?:gear )?(?:bores?|shafts?|fits?)"
_FIT = r"(?:running |fit )?(?:gap|clearance)"
_HEADER = (
    r"(?:(?:please )?(?:i need|i want|give me|create|design|draw(?: up)?|build|make|specify|lay out|model|set up|for|in) )?"
    r"(?:(?:our|the|this|my|a|an|two|pair of|set of|spur|external|compact|keyed|mating|indexing|bench|replacement) )*"
    r"(?:transmission|gears|gear pair)(?: model| assembly)?"
)


def heading(s):
    """Treat a stated purpose as context only in a standalone object heading."""
    return bool(
        re.fullmatch(
            _HEADER + r"(?:(?: is)? for (?:the |a |an )?[a-z]+(?:[ -][a-z]+){0,3})?", s, re.I
        )
        and not re.search(
            r"\b(?:no|except|unless|without|only|unknown|extra|add|not|ignore|instead)\b", s, re.I
        )
    )


def _conventions(s):
    # First collapse the scope of a single total fit. Do not split
    # 'bores and keyways' into two nominal assignments.
    s = _fit_scope(s)
    s = re.sub(
        r"\b(?:total|diametral|diametrical) (?:bores?(?: diameters?)? (?:and|&) keyways?(?: widths?)?) (?:fit )?(?:gap|clearance)\b",
        "total clearance",
        s,
    )
    s = re.sub(
        r"\b(?:total |same |shared |common )?(?:diametral|diametrical|total) " + _FIT + r"\b",
        "total clearance",
        s,
    )
    s = re.sub(r"\b(total clearance) " + _LOCATION + r"\b", r"\1", s)
    s = re.sub(
        r"\b(total clearance (?:of |is |at |to )?" + _LENGTH + r") " + _LOCATION + r"\b", r"\1", s
    )
    s = re.sub(
        r"\b(?:running |fit )?(?:clearance|gap) (?:of )?("
        + _LENGTH
        + r") (?:measured )?on (?:the )?diameter(?: "
        + _LOCATION
        + r")?\b",
        r"total clearance \1",
        s,
    )
    s = re.sub(
        r"\b(?:running |fit )?(?:clearance|gap) (?:measured )?on (?:the )?diameter(?: "
        + _LOCATION
        + r")?\b",
        "total clearance",
        s,
    )
    s = re.sub(
        r"\b(?:the )?(?:two |both )?bores? (?:should |must |shall )?(?:each )?clear (?:their |the )?shafts? by ("
        + _LENGTH
        + r") on (?:the )?diameter\b",
        r"total clearance \1",
        s,
    )
    s = re.sub(
        r"\b(?:mesh )?backlash (?:between (?:the )?(?:gears|teeth)|at (?:the )?(?:gear )?mesh|(?:at|around|on) (?:the )?pitch circle)\b",
        "backlash",
        s,
    )
    return s


def _shared(s):
    s = re.sub(
        r"\b(?:the )?(?:width|side length) (?:of|for) (?:the )?(?:both |each )?(?:square )?keys?\b",
        "key width",
        s,
    )
    s = re.sub(
        r"\b(?:the )?(?:width of (?:both |each )?(?:gear )?faces?|face widths? (?:on|of|for) (?:the )?(?:both|each)(?: gears?)?)\b",
        "face width",
        s,
    )
    s = re.sub(
        r"\b(?:both |each )?(?:gear )?faces? to (?:a )?(?:common )?width(?: of)?\b", "face width", s
    )
    s = re.sub(
        r"\b(?:diameter|od) of (?:the )?(?:both |each )?(shafts?|bores?)\b", r"\1 diameter", s
    )
    s = re.sub(r"\b(?:wide |across (?:the |each )?)faces?\b", "face width", s)
    s = (
        re.sub(r"\b(?:wide |square )keys?\b", "key width", s)
        if not re.search(r"\b(?:wide|square) keys? (?:widths?|sizes?|sides?)\b", s)
        else s
    )
    s = re.sub(
        r"\b(?:diameter )?(shafts?|bores?) (?:should |must )?(?:each )?(?:be |measure |are |is )?("
        + _LENGTH
        + r") (?:across the |in )diameter\b",
        r"\1 diameter \2",
        s,
    )
    s = re.sub(
        r"\b(?:give |use )?(?:both|each) shafts? (?:an? )?diameter of\b", "shaft diameter", s
    )
    s = re.sub(r"\b(?:fit |give )?each (?:shaft )?with (?:a )?(?=(?:key|[0-9]))", "", s)
    s = re.sub(
        r"\b(?:each|both) gears? (?:should |must )?(?:have|share|take|has|takes|needs?) (?:an? )?(?=module|face width|bore)",
        "",
        s,
    )
    s = re.sub(r"\b(?:the )?module (?:for|of) (?:the )?pair\b", "module", s)
    return s


def _intro(s):
    s = re.sub(r"^(?:please |for each side )", "", s)
    s = re.sub(r"^for (?:the |our |my )?[a-z]+ transmission (?=i need |i want |we need )", "", s)
    s = re.sub(r"^(?:on |for )?(?:both|each) gears? (?=take |use |set )", "", s)
    s = re.sub(
        r"^for (?:the )?(?:diameter of )?shafts? diameter add (" + _LENGTH + r") to ",
        r"shaft diameter \1 greater than ",
        s,
    )
    s = re.sub(
        r"^"
        + _HEADER
        + r" (?:, |: )?(?:with |using |use |around |of |has |needs |drawn with |that run on )?",
        "",
        s,
    )
    s = re.sub(
        r"^(?:on|at|for) (?:the )?(?:both |each )?(?:gear )?(?:bores?|shafts?|fits?) (?=(?:i need |allow |leave |use )?(?:[0-9.]+ mm )?total clearance)",
        "",
        s,
    )
    s = re.sub(r"^for (?:the )?running fit (?:of|on) (?:each|both) gears? ", "", s)
    s = re.sub(
        r"^(?:give |for |on )?(?:the )?(?:two|both|each) (?:gears?|wheels?) (?:take |use |make |share |have |need )?(?:an? )?(?=(?:[0-9.]+ (?:mm|cm) )?(?:common |shared )?(?:face|module|bore))",
        "",
        s,
    )
    s = re.sub(r"^(?:for )?(?:the )?gears (?:use|share) ", "", s)
    return s


def _reading(family, index, phrase, shared_total, count_context):
    phrase = _intro(phrase)
    phrase = re.sub(r"^for (" + _ROLE + r") , ", r"\1 ", phrase)
    phrase = re.sub(r"^on (?:the )?(" + _ROLE + r") (?:i need |put |use )?", r"\1 ", phrase)
    phrase = re.sub(r"^(?:same |the same )?(face width) , ", r"\1 ", phrase)
    phrase = re.sub(r"^(.*?\bmodule) gears$", r"\1", phrase)
    phrase = re.sub(
        r"^(.*?\b(?:module|face width|bore)) (?:for|on) (?:the |these )?(?:pair|gears)$",
        r"\1",
        phrase,
    )
    phrase = re.sub(
        r"^(?:compute|calculate|derive) (.+?) (?:as|by doubling) (.+)$",
        lambda m: m[1] + (" twice " if "by doubling" in phrase else " = ") + m[2],
        phrase,
    )
    phrase = re.sub(
        r"^(?:for )?(?:the )?(backlash|face width|module|shaft diameter) (?:use|take) ",
        r"\1 = ",
        phrase,
    )

    names = list(_LABELS.finditer(phrase))
    require(1 <= len(names) <= 2)
    keys = [m.lastgroup for m in names]
    require(set(keys) <= set(FIELDS[family]) and len(set(keys)) == len(keys))
    pattern = _LABELS.sub("@", phrase)
    pattern = re.sub(r"\b(?:the|its|both|this|each|a|an|two) (?=@)", "", pattern)
    pattern = re.sub(r"^(?:and |then |with |using )", "", pattern)
    pattern = re.sub(
        r"^(?:please |then )?(?:make|go with|i would like|both have|give each|give both|start with a pair of|start with|leaving|let|scale|allowing|plan on|cut|fit|machine|mount|assign|run|select|specify|adopt|give|leave|hold|use|allow|choose|set|keep|we want|i want|i need|i'd like) (?:an? |the )?",
        "",
        pattern,
    )
    pattern = re.sub(r"^(?:an? |the |both with )", "", pattern)
    pattern = re.sub(r"^@ (?:should|must) have ", "@ ", pattern)
    pattern = re.sub(
        r"^@ (?:is )?(?:to )?(?:stay |held )?(?:at |to )?(?:half of |half )@",
        "@ is half @",
        pattern,
    )
    pattern = re.sub(
        r"^@ (?:to )?(?:follow|track) @ (?:with )?(" + _LENGTH + r") added$", r"@ = @ + \1", pattern
    )
    pattern = re.sub(r"^@ (?:is |to |at )?@ less (" + _LENGTH + r")$", r"@ = @ - \1", pattern)
    pattern = re.sub(r"^@ (?:need|needs) to be ", "@ ", pattern)
    pattern = re.sub(
        r"^@ (?:is )?(?:at |to )?@ (?:with )?(" + _LENGTH + r") added$", r"@ = @ + \1", pattern
    )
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
    if keys[0] in ("key", "face") and len(keys) == 2:
        pattern = re.sub(r"^@ (twice|half|double) @ in width$", r"@ is \1 @", pattern)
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
        # A name alone does not establish a total vs per-side convention.
        label = names[keys.index("gap")][0]
        if not _TOTAL.search(label) and not (frame.sources == ("gap",) and shared_total):
            require(len(frame_math.interpret(features._prepare(family, frame))) == 1)
            return frame.target, None
    terms = frame_math.interpret(features._prepare(family, frame))
    require(len(terms) == 1)
    return frame.target, terms[0]


def assignments(family, span, shared_total=False):
    """Consume every assignment in a sentence or defer it in full."""
    raw = span.quote
    require(len(raw) <= 768 and not re.search(r"[@#]|\d,\d", raw) and not unsafe(raw))
    if not re.search(r"\b(?:gap|clearance|backlash|fit|allowance)\b", raw, re.I):
        raw = re.sub(r"^for each side (?=use |fit |set )", "", raw, flags=re.I)
    s = _intro(_shared(_conventions(features._normalize(family, raw))))
    s = re.sub(r"^((?:use|take) )?that (?=(?:gear|face|shaft|bore|key) )", r"\1", s)
    s = re.sub(
        r"(?<=mm) on (?:the )?diameter for (?:the )?(?:running )?fit " + _LOCATION + r"$",
        " total clearance",
        s,
    )
    s = re.sub(
        r"^(?:the )?((?:gear )?face|key) (twice|half|double) (.+?) in width$", r"\1 width \2 \3", s
    )
    s = re.sub(
        r"^(?:both |each )?bores? (?:need|needs|have|has) (?:an? )?(?=total clearance)", "", s
    )
    s = re.sub(r"^same face width , ", "face width ", s)
    s = re.sub(
        r"^((?:use |make )?(?:both )?bores? [0-9.]+ (?:mm|cm)(?: in diameter)?) for (?=shafts? )",
        r"\1 , ",
        s,
    )
    s = re.sub(r"^use ([a-z ]+) as (?:the )?((?:shafts?|bores?) diameter)$", r"\2 = \1", s)
    s = re.sub(r"^to get ([a-z ]+) subtract (" + _LENGTH + r") from ([a-z ]+)$", r"\1 = \3 - \2", s)
    s = re.sub(r"\b(?:total )?total clearance of (?:both|each) shafts?\b", "total clearance", s)
    s = re.sub(
        r"^(\d+) teeth each on (?:the )?(" + _ROLE + r") and (?:the )?(" + _ROLE + r")(?= , |$)",
        r"\2 \1 teeth and \3 \1 teeth",
        s,
    )
    s = re.sub(r"\bfinished (?=(?:shaft|bore) diameter)", "", s)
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
    s = re.sub(r"^tooth counts? , ", "teeth ", s)
    s = re.sub(r"^teeth (" + _ROLE + r") ", r"\1 teeth ", s)
    s = re.sub(r"^for (?:the )?(" + _ROLE + r") , ", r"\1 ", s)
    s = re.sub(
        r"(?<!,) (?:with|on) (?=(?:a |an |the )?(?:[0-9.]+ (?:mm|cm) )?(?:gear )?(?:shaft|key|bore|backlash|module|face|total clearance))",
        " , ",
        s,
    )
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
