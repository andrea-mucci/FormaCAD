"""Find measurement roles and directed reference candidates before doing arithmetic.

Offsets are relative to the normalized sentence. Keep the original sentence
index for citations. Neither nominal values, geometry nor a list of missing
fields participates in choosing a source.
"""

import re
from dataclasses import dataclass, replace
from functools import lru_cache

from . import dimensions, measurement_groups, relations
from .ground import segment
from .obligations import OWNERS
from .spec import FIELDS, UNITS, require


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    fields: tuple[str, ...]
    antecedent: int | None = None


@dataclass(frozen=True)
class Frame:
    sentence: int
    target: str
    sources: tuple[str, ...]
    reverse: bool
    pattern: str


@dataclass(frozen=True)
class Sentence:
    index: int
    normalized: str
    mentions: tuple[Mention, ...]
    frames: tuple[Frame, ...]
    covered: bool


@dataclass(frozen=True)
class Inventory:
    family: str
    sentences: tuple[Sentence, ...]

    def describe(self):
        return [
            dict(
                sentence=s.index,
                mentions=[
                    dict(
                        label=s.normalized[m.start : m.end],
                        antecedent=m.antecedent,
                        candidates=[
                            dict(field=k, owner=OWNERS[self.family][k], unit=UNITS[k])
                            for k in m.fields
                        ],
                    )
                    for m in s.mentions
                ],
                assignments=[
                    dict(target=f.target, sources=list(f.sources), pattern=f.pattern)
                    for f in s.frames
                ],
                covered=s.covered,
            )
            for s in self.sentences
        ]


# Reuse the existing owned-label vocabulary. Extend measurements by axis
# and station rather than maintaining a separate grammar for each formula.
_LABELS = {
    "length": r"(?:(?:overall|stock|plate) )?(?:x (?:length|span|extent)|length (?:along|in) x|long side)",
    "width": r"(?:(?:overall|stock|plate) )?(?:y (?:width|span|extent)|width (?:along|in) y|short side)",
    "thickness": r"(?:stock |plate )?(?:z thickness|stock gauge|material thickness|thickness (?:along|in) z)",
    "diameter": r"(?:(?:centred|centered|central|blind|top|round|circular) )*(?:pocket|recess) (?:dia|diameter)|(?:diameter|dia) of (?:the )?(?:round |circular )?(?:pocket|recess)",
    "depth": r"(?:(?:centred|centered|central|blind|top|round|circular) )*(?:pocket|recess) (?:cut )?depth",
    "height": r"(?:total|body|overall|outside|axial) height",
    "twist": r"(?:(?:total|overall|rib|flute|helical) )*(?:twist|turn|rotation)(?: angle)?|(?:twisting|turning|rotating)",
    "bands": r"(?:axial )?(?:bands?|cycles?)(?: count)?",
    "ribs": r"(?:(?:raised|spiral|helical) )?ribs?(?: count)?",
    "flutes": r"(?:(?:spiral|helical) )?flutes?(?: count)?",
    "relief": r"(?:(?:radial|outward) )?(?:rib )?(?:relief|projection)(?: height)?|rib height",
    "floor": r"(?:(?:solid|flat) )?(?:floor|bottom|base) (?:thickness|gauge)",
    "driver": r"(?:driver|driving|input|pinion)(?: gear| wheel)?(?: tooth count| teeth)?",
    "driven": r"(?:driven|output|follower)(?: gear| wheel)?(?: tooth count| teeth)?",
    "face": r"(?:(?:shared|common|gear|axial) )*face width|tooth face(?: width)?",
    "module": r"(?:spur )?(?:gear )?module",
    "backlash": r"(?:(?:gear|mesh|total|circular|tangential) )*backlash",
    "gap": r"(?:(?:common|shared) )?(?:total|diametral|diametrical) (?:(?:fit|assembly|diametral) )?(?:gap|clearance)",
    "key": r"(?:square )?key (?:section )?(?:side|width|size)(?: length)?",
    "shaft": r"(?:main )?shafts? (?:outside )?(?:dia|diameters?|od)",
    "seat": r"(?:bearing )?(?:seat|journal)s? (?:dia|diameters?|od)",
    "hub": r"hub (?:outside |outer )?(?:dia|diameter|od)",
    "bore": r"(?:gear )?bores? (?:dia|diameters?|id)",
}
_STATIONS = {
    "foot": "foot|base",
    "mouth": "mouth|lip|rim",
    "waist": "waist",
    "shoulder": "shoulder",
}


@lru_cache(maxsize=6)
def _terms(family):
    terms = {}
    for key in FIELDS[family]:
        parts = [rx.pattern for rx in dimensions._terms(family).get(key, ())]
        if key in _LABELS:
            parts.append(_LABELS[key])
        if key in _STATIONS:
            where = "(?:" + _STATIONS[key] + ")"
            axis = (
                r"(?:(?:plain|unfluted|mean|outer|outside|unribbed|nominal) )*(?:diameter|od|dia)"
            )
            parts.extend(
                [
                    rf"{where} {axis}",
                    rf"{axis} (?:of |at )?(?:the )?{where}",
                    rf"(?:(?:plain|unribbed|unfluted|mean|outer|outside) )+{where} (?:diameter|od|dia)",
                ]
            )
        if key in ("upper", "lower"):
            station = r"(?:lip|mouth|rim|top)" if key == "upper" else r"(?:bottom|base|floor|foot)"
            parts.extend(
                [
                    rf"(?:{key}|{station}) (?:radial )?wall(?: gauge| thickness)?",
                    rf"(?:radial )?wall(?: thickness)? at (?:the )?(?:inner |cavity )?{station}",
                ]
            )
        if key == "face" and family == "spindle":
            parts.append(
                r"(?:axial )?hub (?:axial )?(?:face )?(?:width|length)|axial width of (?:its|the hub) face"
            )
        if key == "amplitude":
            parts.append(r"radial flute amplitude")
        # Keep independent alternatives. A shorter match must never mask
        # a longer one at the same position.
        terms[key] = [re.compile(r"(?<!\w)(?:" + p + r")(?!\w)") for p in parts]
    return terms


# Bring the two halves of a discontinuous owned measurement together.
# The intervening quantity stays verbatim, including its unit. These are
# grammar rewrites, not conversions or guesses based on magnitude.
_QUANTITY = r"[0-9]+(?:\.[0-9]+)? (?:mm|cm|(?:centi|milli)met(?:er|re)s?)"
_AXIS = {
    "spindle": r"(?:main )?shafts?|hub|(?:bearing )?(?:journals?|seats?)",
    "gears": r"shafts?|(?:gear )?bores?",
    "transmission": r"shafts?",
    "plate": r"(?:pocket|recess)",
    "vase": r"foot|mouth|rim|waist|shoulder",
    "ornament": r"foot|mouth|rim",
}


def _owned(family, s):
    owner = r"\b(" + _AXIS[family] + r")"
    size = r"((?:outside |outer |mean )?(?:diameters?|od|dia))"
    quantity = "(" + _QUANTITY + ")"
    s = re.sub(owner + r" (?:has|have|with) (?:an? )?" + size + r"\b", r"\1 \2", s)
    s = re.sub(
        owner
        + r" (?:(?:has|have|of|are|is|measures?) )?(?:an? )?"
        + quantity
        + r" (?:in )?"
        + size
        + r"\b",
        r"\1 \3 \2",
        s,
    )
    s = re.sub(r"\b" + size + " " + owner + r"\b", r"\2 \1", s)
    if family in ("spindle", "transmission"):
        s = re.sub(
            r"\b(?:square )?keys? (?:(?:is|are) )?" + quantity + r" wide\b", r"key width \1", s
        )
    if family in ("ornament", "vase"):
        # An explicit plural heading scopes a list of profile stations.
        # Bare station names outside this construction are insufficient.
        heading = re.fullmatch(
            r"(?:set |use )?(?:the )?((?:(?:outside|mean|outer|plain) )*diameters|ods)"
            r"(?: before (?:fluting|ribbing))? (?:are |of |to |: )?(.+)",
            s,
        )
        if heading:
            cells = re.split(r" , (?:and )?| and ", heading[2])
            pairs = []
            for cell in cells:
                m = re.fullmatch(quantity + r" (?:at|for) (?:the )?(" + _AXIS[family] + ")", cell)
                if not m:
                    break
                pairs.append(m[2] + " diameter " + m[1])
            else:
                if len(pairs) >= 2:
                    return " , ".join(pairs)
        s = re.sub(
            r"\b(ribs?|flutes?|bands?) (?:at|of) (?="
            + _QUANTITY
            + r" (?:radial |flute |rib )?(?:amplitude|relief))",
            r"\1 and ",
            s,
        )
    return s


def _normalize(family, quote):
    s = relations._plain(quote).translate(str.maketrans("×÷−", "*/-"))
    s = re.sub(r"(?<=\d)(?=mm\b|cm\b|deg(?:rees?)?\b)", " ", s)
    s = re.sub(r"(?<=\d)-(?=tooth\b)", " ", s)
    s = re.sub(r"([,:()=+*/%°-])", r" \1 ", s)
    return _owned(family, " ".join(s.split()))


def _mentions(family, s):
    matches = set()
    for k, variants in _terms(family).items():
        for rx in variants:
            matches.update((m.start(), m.end(), k) for m in rx.finditer(s))
    # Prefer the most specific full measurement. Do not silently break
    # crossing spans or ties between two different fields.
    result = []
    for a, b, k in sorted(matches, key=lambda t: (t[0], -t[1], t[2])):
        if result and result[-1].end > a:
            last = result[-1]
            if (a, b) == (last.start, last.end) or b > last.end:
                return ()
            continue
        result.append(Mention(a, b, (k,)))
    return tuple(result)


_POINTER = re.compile(
    r"\b(?:(?:(?:this|that|either|one of (?:those|these|the)(?: two)?) "
    r"(diameters?|widths?|thickness(?:es)?|measurements?|values?|dimensions?))|"
    r"(?:the )?(former|latter)|one of (?:those two|them))\b"
)


def _pointer(s, mentions, previous):
    hits = list(_POINTER.finditer(s))
    if len(hits) != 1 or not mentions:
        return mentions
    match = hits[0]
    if any(m.start < match.end() and match.start() < m.end for m in mentions):
        return mentions
    # A same-sentence antecedent needs an explicit clause boundary.
    # Require exactly one prior local measurement and a typed pointer.
    local = re.search(r" (?:and|then|,) ", s[: match.start()])
    if (
        local
        and len(mentions) == 2
        and mentions[0].end <= local.start() <= mentions[1].start
        and match[1]
    ):
        keys = mentions[0].fields
        ancestor = previous.index + 1 if previous else 1
    elif previous and previous.covered and not any(f.sources for f in previous.frames):
        keys = tuple(f.target for f in previous.frames)
        ancestor = previous.index
    else:
        return mentions
    if not 1 <= len(keys) <= 2 or len(set(keys)) != len(keys):
        return mentions
    if match[2]:
        if len(keys) != 2:
            return mentions
        keys = (keys[int(match[2] == "latter")],)
    elif match[0].startswith(("one of", "either")) and len(keys) != 2:
        return mentions
    noun = match[1] or ""
    if (
        noun.startswith("width")
        and not set(keys) <= {"width", "face"}
        or noun.startswith("diameter")
        and not set(keys) <= relations._DIAMETERS
        or noun.startswith("thick")
        and not set(keys) <= relations._THICKNESSES
    ):
        return mentions
    ref = Mention(match.start(), match.end(), keys, ancestor)
    return tuple(sorted((*mentions, ref), key=lambda m: m.start))


def _frame(index, phrase, roles):
    # A shared operator must explicitly scope the alternatives. In
    # particular "half A or B" does not mean "half of either A or B".
    if len(roles) == 3 and phrase.count(" or ") == 1:
        m = re.search(
            r"(?:\( (?:either )?@ or @ \)|either @ or @(?=$| (?:for|to get|to set|to obtain|to give|to drive|as) @$))",
            phrase,
        )
        if not m:
            m = re.search(r"(?<= = )@ or @$|(?<= is )@ or @$", phrase)
        if not m:
            return
        i = phrase[: m.start()].count("@")
        roles = roles[:i] + [roles[i] + roles[i + 1]] + roles[i + 2 :]
        phrase = phrase[: m.start()] + "@" + phrase[m.end() :]
    if len(roles) == 1 and len(roles[0]) == 1:
        return Frame(index, roles[0][0], (), False, phrase)
    if len(roles) != 2 or " or " in phrase:
        return
    reverse = bool(
        re.search(
            r"(?:for|as|to get|to obtain|to set|to give|to drive|to control|to determine|to define|to size) @$",
            phrase,
        )
        or re.match(r"^(?:copy @ (?:to|into)|@ (?:drives|controls|determines) )", phrase)
    )
    if re.search(r" (?:same .+ as|as (?:wide|deep|thick|long|tall) as|than for) @$", phrase):
        reverse = False
    targets, sources = roles[::-1] if reverse else roles
    if len(targets) != 1 or len(set(sources)) != len(sources) or targets[0] in sources:
        return
    if any(UNITS[k] != "mm" for k in targets + sources):
        return
    return Frame(index, targets[0], sources, reverse, phrase)


_BREAK = re.compile(
    r" , (?:and |then |with )?| (?:and|with|using|then) | (?<=teeth )(?:at|turns|drives) (?=@)| (?<=@ )at (?=@)| (?<=mm )by (?=\d)| (?<=@ )by (?=\d+(?:\.\d+)? (?:mm|cm) @)"
)


def _prepare(family, frame):
    """Peel known subject/verb prefixes, never arbitrary leading context."""
    subject = measurement_groups._SUBJECT[family]
    s = frame.pattern
    s = re.sub(
        r"^(?:please )?(?:we need|i want|i need|build|model|draw|design|make|create|lay out|draft|for|in|my) (?:the |a |an |this )?(?=(?:"
        + subject
        + r")\b)",
        "",
        s,
    )
    s = re.sub(
        r"^(?:"
        + subject
        + r") (?:, |: )?(?:with |using |of |needs |uses |is |has |measuring )?(?:a |an )?",
        "",
        s,
    )
    if not frame.reverse:
        s = re.sub(
            r"^(?:then |please )?(?:set|fix|specify|keep|choose|give it|call out|provide|make|allow|leave|measure|use|take|have|hold|put|i want|i need|i have|i'd like|want|give|begin with|start with|we need|obtain|cut it to) (?:an? |the )?",
            "",
            s,
        )
    s = re.sub(r"^(?:a |an |the |both with |using |fixed )", "", s)
    if frame.target in {"gap", "backlash", "seat"}:
        suffix = {
            "gap": "on the fits|at the fits",
            "backlash": "at the mesh",
            "seat": "at the ends",
        }
        s = re.sub(r" (?:" + suffix[frame.target] + r")$", "", s)
    if frame.target in {"wall", "upper", "lower", "floor", "thickness"} and not frame.sources:
        s = re.sub(r"(?<=mm) thick$", "", s)
    return replace(frame, pattern=s)


def _sentence(family, span, previous):
    raw = span.quote
    if len(raw) > 768 or "@" in raw:
        return Sentence(span.index, "", (), (), False)
    s = _normalize(family, raw)
    mentions = _pointer(s, _mentions(family, s), previous)
    parts = []
    pos = 0
    for m in mentions:
        parts.extend([s[pos : m.start], " @ "])
        pos = m.end
    parts.append(s[pos:])
    pattern = " ".join("".join(parts).split())
    pattern = re.sub(r"\b(?:the|its|this|that|both|each|a|an) (?=@)", "", pattern)
    # A boundary needs a named measurement on both sides. A comma
    # before an instruction or a trailing modifier stays with its clause.
    pattern = re.sub(r"^(?:to (?:size|set|define|obtain)|for) @ , ", "for @ ", pattern)
    cuts = []
    start = 0
    for match in _BREAK.finditer(pattern):
        if (
            re.search(r"@ (?:with|using) $", pattern[start : match.end()])
            and not re.search(r"\d", pattern[start : match.start()])
            and re.match(r"\d+ teeth", pattern[match.end() :])
        ):
            continue
        if pattern[start : match.start()] == "for @":
            continue
        if "@" in pattern[start : match.start()] and "@" in pattern[match.end() :]:
            cuts.append(pattern[start : match.start()])
            start = match.end()
    cuts.append(pattern[start:])
    frames = []
    i = 0
    for phrase in cuts:
        n = phrase.count("@")
        roles = [m.fields for m in mentions[i : i + n]]
        i += n
        frame = _frame(span.index, phrase, roles)
        if frame:
            frames.append(_prepare(family, frame))
    return Sentence(span.index, s, mentions, tuple(frames), len(frames) == len(cuts))


def identify(family, text):
    """Identify fields before interpreting any amounts or operators."""
    require(family in FIELDS)
    sentences = []
    for span in segment(text):
        sentences.append(_sentence(family, span, sentences[-1] if sentences else None))
    return Inventory(family, tuple(sentences))
