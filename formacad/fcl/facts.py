"""Finite engineering English. Extract a complete, typed ledger without seeing a draft."""

import re
from dataclasses import dataclass
from fractions import Fraction

from .boundary import PATTERNS
from .evidence_check import (
    ADDITIONAL,
    LEX,
    NUMBERS,
    OD,
    RADIUS,
    SIDE,
    STOP,
    convert,
    has,
    marks,
)
from .ground import Reading, segment
from .reliable import INCOMPATIBLE
from .safeguard import EXTRA
from .spec import FIELDS, expr, require
from .surface import inspect
from .veto import NOUN
from .vocabulary import SHAPE

MORE = set(
    """adjustment adjusts adjusting allow allows allowance amount apart arbour assembly
axles axial blank body build called carries centreline centred cm compact counterclockwise
cutting deck dimension dimensions diametrically double drives end equal equals equally exposed
fit flanks floor floors freely free gauge gears given goes held hollow hub interlace interlacing
interwoven journal journals keyed leaves leaving lines loose lower maintained maintains midpoint
mill moving nominal od output overall passes pinion pins plain preserve provide radius
reduction reference rise rises rising rotating rotation runs scalable seats sets shafts short
smooth spec spiral spindle split stationary stays steps surface teeth taper tapers tapering tied
tooth toward towards total track tracking tracks transmission uniform upwards vessels
view viewed viewing wheel wheels winds winding within work would written driver driven
follower ribbing i'd like pick picked settled haven't still open deciding decide either want my
bore bores cut clearance clear clearances keyway keyways on side sides gap respectively
axially spanning going across above down end outer give layout unspecified determined
describes fixed radius width diameter diameters height tall high measured changes change
during edits size sizes every if when resized based shall should retaining retainers clips clip
freely centre centered maintain always track matching match outside plain measure design
position need spaced evenly takes take measurements set units only common square
from bottom to top base midheight below above respectively counterclockwise anticlockwise
amplitude simple round specify cutter lower upper mm waist shoulder cross thicknesses
remaining enough at side whose same all below fluting both constant step mouth mid axial
contour crossing pattern turning put pressure profile relief projecting sizes pair bearings
bearing envelopes envelope annular seat cylindrical detail section fit millimeters follows final
project viewer means make there specified spur external identical rim
one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
sixteen seventeen eighteen nineteen twenty rotating narrow case requires keep smaller giving
middle rising ribbed between leave choice greater toward under wall stock single pocket
rectangular machined thick as total ended decorated diameter radial outer pairs
input shaft geared each per measure angle travels seen we need smaller giving middle
driving stepping count even halfway them upward am added matched starts adding running push
increasing onto gets datum beneath shorter cavity spin pin hold midway over automatically way slab
alike calls radially low but under turn section""".split()
)

DENY = (
    r"boss|flange|ring|enclosure|support|bush|gearbox|inlet|hardware|pitch|root|flank|"
    r"bevel|supplementary|tapped|inwards?|opened|tip|alternative|crescent|tapered bore|"
    r"thread|counter|normal|tangent|off|sloping|axis of|rather|closing|corner|bevel|"
    r"across (?:the )?flats|radial backlash|per (?:flank|tooth)|backlash (?:on |for )?each|"
    r"end play|one end|each end|across (?:the )?(?:ribs|crests|flutes)|outside of the ribs"
)

NAMES = {
    "plate": r"plate|rectangular blank",
    "gears": r"spur",
    "transmission": r"spur",
    "spindle": r"spindle|keyed shaft",
    "vase": r"vase",
    "ornament": r"ornament(?:al)?|vessel",
}


def scope(f, text, reply="", *, additional=frozenset()):
    inspect(text, f, reply)
    require(all(ch.isascii() or ch in "’°Øø⌀" for ch in text))
    s = re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()
    require(re.fullmatch(r"[a-z0-9 ,.'?:°ø⌀;\-]+", s))
    require(not re.search(r"(?<![a-zA-Z])(?:MM|Mm|mM|Cm|cM|CM)(?![a-zA-Z])", text))
    require(
        not has(
            "radii|hollow (?:crossing |interlaced )?(?:ribs?|flutes?|keys?|shafts?)|ribs? (?:are |must be )?hollow|round keys?|key diameter|keys? of diameter|tapered pocket|tapered blind pocket|per flank|per tooth",
            s,
        )
    )
    if f in ("spindle", "transmission"):
        require(
            not has(
                "round|oblong|triangular|rectangular|pin|cylindrical key|side clearance|length of the key",
                s,
            )
        )
    if f == "plate":
        require(not has("taper|tapers|tapered|tapering|side|end|along z from|stock above", s))
    require(
        not re.search(
            r"\b(?:diameter|length|height|thickness|width|depth)\s*(?:to|is)?\s*[-+]\s*\d",
            s,
        )
    )
    require(not any(re.search(rx, s) for rx in PATTERNS))
    require(not INCOMPATIBLE.search(s) and not has(DENY, s))
    test = re.sub(r"\bunder (?:the )?(?:pocket|recess|cut)\b", "beneath the pocket", s)
    test = re.sub(r"\bdecide (?:on|between)\b", "choose between", test)
    if f == "ornament":
        test = re.sub(r"\bover (?=\d+ axial cycles?)", "with ", test)
    require(not STOP.search(test.replace("i'm", "i am")))
    require(
        [m.span() for m in NUMBERS.finditer(s) if m[0][0].isdigit()]
        == [m.span() for m in re.finditer(r"\d+(?:\.\d+)?", s)]
    )
    vocabulary = (
        additional | LEX | MORE | set(SHAPE.get(f, "").split()) | set(ADDITIONAL[f].split())
    )
    require(all(w in vocabulary for w in re.findall(r"[a-z]+(?:'[a-z]+)?", s)))
    if not reply:
        require(has(NAMES[f], s))
        if f == "plate":
            require(
                has("pocket|recess", s)
                and has("center|centre|centered|centred|central|centrally|middle", s)
            )
        if f == "transmission":
            require(has("keys?|keyed", s) and has("transmission|gears?|pair", s))
        if f == "spindle":
            require(has("keyed|key", s))
        if f == "vase":
            require(has("flutes?|fluted|fluting", s))
        if f == "ornament":
            require(has("ribs?|ribbed|interlaced|crossing", s))
    if f != "transmission":
        require(not has(EXTRA[f].replace("|cross|", "|"), s))
    if f == "plate":
        require(
            not has(
                "edges?|through|midplane|midpoint|lower|across the plate|from the center|bottom|radial|opening|slope",
                s,
            )
        )
    if f in ("spindle", "transmission"):
        require(
            not has(
                "axial gap|end clearance|along the shaft|key length|key height|hub bore|inner|inside|step|spline|thread|spring|idler|helical|gear bore diameter|extra",
                s,
            )
        )
    if f in ("vase", "ornament"):
        require(not has(OD + "|bottom up view|lower end|from beneath|per side|inner|down", s))
        if f == "ornament":
            require(not has("taper|tapers|tapering", s))
    if f == "gears":
        require(not has("per side|each side|bearings?|clips?|inner|inside", s))
    return s


def role(f, s):
    """Infer one owner per atomic clause. Diameter, width and clearance have local meanings."""
    if f == "plate":
        require(not has("floor|residual|material left|beneath|remaining", s))
        candidates = {
            "length": "x|length|long",
            "width": "y|width|wide",
            "thickness": "z|thick|thickness|gauge",
            "diameter": "diameter|dia|radius|ø|⌀",
            "depth": "depth|deep|down|descends?|plunge",
        }
        if has("stock", s) and not has(
            "pocket|recess|length|width|x|y|depth|deep|diameter|radius", s
        ):
            return "thickness"
    elif f in ("gears", "transmission", "spindle"):
        if has("backlash", s):
            require(not has("radial|each|side|flank|per|clearance|gap", s))
            return "backlash"
        if has("clearance|allowance|gap|play|clear by", s):
            require(
                not has(
                    "end|axial|along|key(?!way)|flank|tooth|teeth|journal|hub|bearing",
                    s,
                )
            )
            require(
                has(
                    "total|diametral|diametrical|per side|each side|either side|radial|bores?|keyways?",
                    s,
                )
            )
            return "gap"
        if has("keys?", s):
            require(not has("diameter|radius|round|circular|along", s))
            require(not has("clear|long|ends?|length|height|depth|axial|shaft|bore|hub", s))
            return "key"
        if has("teeth|tooth", s) and not has("width", s):
            return unique(
                {
                    "driver": "input|driver|driving|pinion",
                    "driven": "output|driven|follower",
                },
                s,
            )
        if has("face width|face|axial width|wide|width", s) and not has(
            "diameter|radius|od|bore|shaft", s
        ):
            return "face"
        candidates = {
            "module": "module",
            "shaft": "shafts?|axles?|arbors?|pins?",
            "bore": "bores?",
            "hub": "hub",
            "seat": "seats?|journals?",
            "driver": "driver|input|pinion",
            "driven": "driven|output|follower",
        }
    else:
        if has("degrees?|deg|ccw|counterclockwise|anticlockwise", s) or "°" in s:
            require(has("ccw|counterclockwise|anticlockwise", s))
            return "twist"
        if has("amplitude|excursion|projection|relief", s):
            require(
                not has(
                    "diameter|radius|thickness|high|deep|height|foot|mouth|waist|shoulder",
                    s,
                )
            )
            return "amplitude" if f == "vase" else "relief"
        if has("swell|bulge", s):
            require(not has("diameter|radius|width", s))
            return "swell"
        if has("floor|bottom thickness", s) and not has("wall|diameter|radius|foot|mouth", s):
            return "floor"
        if has("walls?", s):
            require(not has("diameter|radius|floor", s))
            return (
                "wall"
                if f == "ornament"
                else unique({"lower": "lower|bottom|base", "upper": "upper|top|rim"}, s)
            )
        if has("flutes?|ribs?|cycles?|bands?", s) and not has(
            "diameter|radius|height|high|tall", s
        ):
            return unique({"flutes": "flutes?", "ribs": "ribs?", "bands": "bands?|cycles?"}, s)
        candidates = {
            "foot": "foot|base",
            "waist": "waist",
            "mouth": "mouth|lip|rim",
            "shoulder": "shoulder",
            "height": "tall|height|high",
        }
    return unique(candidates, s)


def unique(names, s):
    matches = [k for k, rx in names.items() if has(rx, s)]
    require(len(matches) == 1)
    return matches[0]


def noun(f, s):
    s = re.sub(r"^(?:(?:of|the|its|both|each|main|my|a|an|fixed) )+", "", s.strip())
    s = re.sub(r"\bdiameters\b", "diameter", s)
    s = s.replace(" dimension", "")
    return unique({k: "^(?:" + NOUN[k] + ")$" for k in FIELDS[f] if k in NOUN}, s)


def link(f, s, m):
    """Return (target, driver, operation) from words only, including forward references."""
    require(not has(RADIUS + "|" + SIDE, s) and len(m) <= 1)
    if f == "plate" and has("residual|remaining|leave|left|beneath|underneath|floor|under", s):
        require(
            len(m) == 1
            and not has(
                "deep|depth|plunge|down|from|above|plus|minus|twice|half|diameter|radius",
                s,
            )
        )
        require(
            has(
                "floor|residual (?:stock|material)|remaining (?:stock|material)|material (?:left|under|beneath|underneath)|stock (?:left|under|beneath|underneath)",
                s,
            )
        )
        return "depth", "thickness", "-"
    s = re.split(r"\b(?:when|whenever|even if|during|for any|with every)\b", s)[0].strip()
    s = re.sub(r"^(?:as that size changes |center it on the plate and )", "", s)
    s = s.replace("circular pocket diameter", "pocket diameter")
    s = re.sub(
        r"^(?:(?:and|link|keep|make|use|set|always|maintain|hold|let|please|the|both|have|each|take|give|drive) )+",
        "",
        s,
    )
    s = re.sub(
        r"\b(?:is|be|to|of|should|must|at|always|stays?|will|shall|tied|follows?|tracks?|equals?|equal|matches?|from|same as|as|linked|remains?)\b",
        " ",
        s,
    )
    s = re.sub(r" +", " ", s).strip()
    op = None
    if not m:
        parts = re.split(r"\b(twice|double|half)\b", s)
        if len(parts) == 3:
            a, operator, b = parts
            op = "/2" if operator == "half" else "*2"
        else:
            require(len(parts) == 1)
            possible = [(s[:i], s[i + 1 :]) for i, c in enumerate(s) if c == " "]
            pairs = set()
            for a, b in possible:
                try:
                    pairs.add((noun(f, a), noun(f, b)))
                except ValueError:
                    pass
            require(len(pairs) == 1)
            k, d = pairs.pop()
            return k, d, ""
    else:
        s = re.sub(
            r"\b\d+(?:\.\d+)?\s*(?:mm|cm|millimetres?|millimeters?|centimetres?|centimeters?)\b",
            "#",
            s,
        )
        o = re.fullmatch(
            r"(.+?) # (larger|smaller|bigger|greater|less|more|wider|narrower|shorter|longer|thicker|thinner|below|above)(?: than)? (.+)",
            s,
        )
        if o:
            a, w, b = o.groups()
            op = (
                "+" if w in "larger bigger greater more wider longer thicker above".split() else "-"
            )
        else:
            o = re.fullmatch(r"(.+?) (plus|minus|less) #", s)
            require(o)
            base, w = o.groups()
            a, b, op = link(f, base, [])
            require(not op)
            return a, b, "+" if w == "plus" else "-"
    return noun(f, a), noun(f, b), op


@dataclass(frozen=True)
class Ledger:
    plan: Reading
    evidence: dict

    @property
    def state(self):
        r = self.plan
        return ("ambiguous " if r.options else "missing ") + r.missing if r.missing else "complete"


REL = r"half|twice|double|plus|minus|smaller|bigger|above the|below the|less|more|larger|greater|wider|narrower|thicker|thinner|shorter|longer|matches?|matched|equals?|same as|follows?|tracks?|tie|tied|link|linked|depends|identical"


def clauses(s):
    # Split coordination only where both sides carry a quantity or a dependency.
    if has("or|choose between|deciding between|choice|picked between|open between", s):
        yield s, 0
        return
    cuts = [0]
    for sep in re.finditer(r",|\band\b|\bwith\b|\bby\b|\bover\b", s):
        left = s[cuts[-1] : sep.start()]
        if not (marks(left) or has(REL, left)):
            continue
        if not (marks(s[sep.end() :]) or has(REL, s[sep.end() :])):
            continue
        if has("bore|bores", left) and s[sep.end() :].strip().startswith("keyway"):
            continue
        if sep[0] == "by" and not has("x|length|long", left):
            continue
        cuts.append(sep.end())
    cuts.append(len(s))
    for a, b in zip(cuts, cuts[1:]):
        sub = s[a:b].strip(" ,")
        yield sub, a + s[a:b].index(sub)


def convert_one(k, m, s, offset, p, is_link=False):
    val, e = convert(
        k,
        m,
        s,
        s.replace("on either side", "per side").replace("either side", "per side"),
        is_link,
    )
    if k == "gap" and has(SIDE, s):
        require(not has("total|diametral", s))
    i = offset + m.pos
    require(p.quote[i : i + len(m.raw)].lower() == m.raw)
    require(k != "gap" or not has("each side|either side|per side", s) or e["scale"] in (2, 20))
    e.update(offset=i, absolute=p.start + i, turn=p.turn, sentence=p.index)
    return val, e


def choice(f, s, ms):
    require(
        len(ms) == 2
        and not has("remaining|residual|leave a|under|less|more|thinner|thicker|deep.+floor", s)
    )
    sep = has("or|and", s)
    require(sep and ms[0].end <= sep.start() < ms[1].pos)
    k = role(f, s)
    require(not has(RADIUS + "|" + SIDE, s))
    options = tuple(Fraction(convert(k, m, s, s)[0]) for m in ms)
    require(len(set(options)) == 2)
    return k, options


def extract(f, text):
    scope(f, text)
    spans = segment(text)
    evidence = {}
    ask = ""
    opts = ()
    for p in spans:
        base = p.quote.lower().replace("’", "'").replace("-", " ")
        for raw, start in clauses(base):
            s = raw.strip()
            ms = marks(s)
            if has(
                "or|choose between|deciding between|choice|picked between|open between",
                s,
            ):
                require(not ask)
                ask, opts = choice(f, s, ms)
                continue
            linked = has(REL, s) or (
                f == "plate" and has("floor|remaining|residual|beneath|underneath|material left", s)
            )
            if not ms and not linked:
                require(
                    has(
                        NAMES[f]
                        + "|pocket|recess|keyway|clip|bearing|fluting|profile|vase|ornament|gear|keyed|spindle|transmission|shaft|ribs|flutes",
                        s,
                    )
                )
                continue
            if linked:
                k, d, operator = link(f, s, ms)
                require(k != d)
                v = d + operator
                info = dict(depends=d, basis="link", sentence=p.index, turn=1)
                if ms:
                    val, info = convert_one(k, ms[0], s, start, p, True)
                    v += val
                    info.update(depends=d, basis="link")
            else:
                require(len(ms) == 1)
                k = role(f, s)
                v, info = convert_one(k, ms[0], s, start, p)
            require(k in FIELDS[f] and k not in evidence)
            evidence[k] = dict(info, binding=expr(k, v), clause=s)
    left = [k for k in FIELDS[f] if k not in evidence]
    require(len(left) <= 1 and (not ask or left == [ask]))
    facts = tuple(
        (k, evidence[k]["binding"], evidence[k]["sentence"]) for k in FIELDS[f] if k in evidence
    )
    return Ledger(Reading(f, tuple(spans), facts, left[0] if left else "", opts), evidence)
