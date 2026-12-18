"""Source-only dimension bindings for review.

Try lossless, typed clause readings first. A rewrite is evidence only when
the whole equation parses. The original source and citation never change.
"""

import re
from dataclasses import replace
from fractions import Fraction

from . import dimensions as dim, equations, relations, requirements
from .clauses import pieces
from .decision import FAIL
from .evidence_check import LENGTH_UNITS, SIZES, decimal
from .ground import segment
from .spec import FIELDS, NUM, require
from .worksheet import worksheet

_Q = relations._Q
_OWNER = {
    "plate": r"(?:circular |round |blind )?(?:pocket|recess)",
    "spindle": r"(?:main )?shaft|hub|(?:bearing )?(?:seat|journal)s?",
    "gears": r"shafts?|(?:gear )?bores?",
    "transmission": r"shafts?",
    "vase": "foot|base|waist|shoulder|lip|rim|mouth",
    "ornament": "foot|base|lip|rim|mouth",
}
_RADIUS = r"(?:(?:mean|plain|outer|outside|external) )?radius"
_ARTICLE = r"(?:(?:the|each|both|a|an|its|one) )?"
_COMMAND = r"(?:(?:please )?(?:use|set|specify|give|turn|make|keep|take|allow|choose|start from) )?"
_UNCLEAR = re.compile(
    r"(?i:\b(?:proposed|suggested|guess|estimate[ds]?|nominally about|optional|provisional|"
    r"almost|except|unless|alternatively|un(?:decided|specified|known)|assume|might|"
    r"regardless of (?!plate thickness$)|different|whichever|rounded|somewhere|"
    r"near(?:ly)?|roughly|circa|prefer|at most|at least|awaiting|still to decide)\b)"
    r"|(?<![a-zA-Z])(?:MM|Mm|mM|Cm|cM|CM)(?![a-zA-Z])|\d,\d|[~<>≈±?]",
)


def _mm(m):
    return Fraction(m["n"]) * LENGTH_UNITS[m["u"]]


def _radius(f, s):
    """Only convert a single owned radius. Never reinterpret radial relief."""
    if f in ("gears", "transmission"):
        if re.search(r"\b(?:one|single|left|right|input|output|driver|driven)\b", s):
            return
    elif re.search(r"\b(?:both|each)\b", s) and not re.search(r"\b(?:seats?|journals?)\b", s):
        return
    owner = rf"{_ARTICLE}(?:(?:outside|outer|plain|mean) )?(?P<owner>{_OWNER[f]})"
    verb = r"(?:(?:is|of|to|at|=|measures?) )?"
    for spec in (
        rf"{owner} (?:(?:has|have|with) (?:a |an )?)?{_RADIUS} {verb}{_Q}",
        rf"{_RADIUS} (?:of |at ){owner} {verb}{_Q}",
        rf"{_RADIUS} {verb}{_Q} (?:for|at|of) {owner}",
        rf"{_Q} (?:as |for )?(?:the )?{_RADIUS} (?:of|at) {owner}",
        rf"at {owner} (?:the )?{_RADIUS} {verb}{_Q}",
    ):
        m = re.fullmatch(_COMMAND + r"(?:the |a |an )?" + spec, s)
        if not m:
            continue
        name = m["owner"].split()[-1]
        if name != "recess":
            name = name.removesuffix("s")
        k = {
            "rim": "mouth",
            "lip": "mouth",
            "base": "foot",
            "journal": "seat",
            "pocket": "diameter",
            "recess": "diameter",
        }.get(name, name)
        if k in SIZES and k in FIELDS[f]:
            return k, decimal(2 * _mm(m))


def _counts(f, s):
    if f in ("gears", "transmission"):
        s = re.sub(r"(?<=\d)-tooth\b", " tooth", s)
        m = re.fullmatch(
            r"(?:the )?(\d{1,6}) (?:teeth|tooth (?:gear|wheel)) (?:drives?|driving) "
            r"(?:the )?(\d{1,6}) (?:teeth|tooth (?:gear|wheel))",
            s,
        )
        if m:
            return [("driver", m[1]), ("driven", m[2])]
        m = re.fullmatch(
            r"(?:the )?(driver|input|driving|driven|output|follower)(?: (?:spur )?(?:gear|wheel))?"
            r" (?:tooth count|teeth)(?: is| =)? (\d{1,6})",
            s,
        )
        if m:
            return [("driver" if m[1] in ("driver", "input", "driving") else "driven", m[2])]
    m = re.fullmatch(
        r"(?:the )?(rib|flute|band|axial cycle)(?:s| count)(?: is| are| =)? (\d{1,6})",
        s,
    )
    if m:
        k = "bands" if m[1] == "axial cycle" else m[1] + "s"
        if k in FIELDS[f]:
            return [(k, m[2])]


_INTRO = {
    "plate": "(?:rectangular )?plate",
    "gears": "(?:external )?(?:spur )?gear pair",
    "transmission": "(?:keyed )?(?:spur |gear )?transmission",
    "spindle": "(?:keyed )?spindle(?: assembly)?",
    "ornament": "(?:hollow |ribbed )?ornament",
    "vase": "(?:hollow |fluted )?vase",
}
_LOW = r"(?:cavity |inner |inside )?(?:floor|base|bottom|foot)"
_HIGH = r"lip|rim|mouth|top"


def _clause(f, s):
    """Peel a named subject only in its own dialect. No arbitrary prefix search."""
    noun = _INTRO[f]
    return re.sub(
        rf"^(?:(?:please )?(?:lay out|make|build|create|design|model|draw|i need|i want) (?:a|an) {noun} (?:with|whose)|for (?:this|the) {noun},?) ",
        "",
        s,
    )


def _station(s):
    """Resolve the wall station separately from its thickness and the floor."""
    m = re.fullmatch(
        rf"(?:the )?(?:(lower|upper) )?(?:radial )?wall(?: thickness)? "
        rf"(?:is |of |measures )?{_Q}(?: thick)?(?: radially)? at (?:the )?({_LOW}|{_HIGH})",
        s,
    )
    if m:
        k = "lower" if re.fullmatch(_LOW, m[4]) else "upper"
        require(not m[1] or m[1] == k)
        return k, decimal(_mm(m))


def _veto_station(book, span):
    # A rejected "thick at the floor" assertion can be a competing lower
    # wall claim even when the ordinary noun matcher found only "floor".
    if book.family != "vase" or not (
        span.index in book.unexplained or any(i == span.index for i, _ in book.warnings)
    ):
        return
    s = relations._plain(span.quote)
    if re.search(r"\b(?:wall|radial thickness|thick|taper)\b", s):
        for k, rx in (("lower", _LOW), ("upper", _HIGH)):
            if re.search(rf"\b(?:{rx})\b", s):
                book.withheld.add(k)


def _owned(f, s):
    """Normalize measurement names, preserving every unmatched operator."""
    if f in ("ornament", "vase"):
        s = re.sub(r"\bfull height\b", "overall height", s)
        if "diameter" in s:
            s = re.sub(
                r"\bthat of (?:the )?(foot|waist|shoulder|mouth|rim|lip)$", r"\1 diameter", s
            )
        s = re.sub(
            r"\b(?:,? ?also )?before (?:adding (?:the )?)?(?:ribbing|fluting|ribs|flutes)\b", "", s
        )
        s = re.sub(
            r"\b(?:mean |plain |outside |outer |unribbed |unfluted )+(foot|waist|shoulder|mouth|rim|lip) (?:outside |outer )?diameter\b",
            r"\1 diameter",
            s,
        )
        s = re.sub(r"\bsolid floor\b", "floor", s)
        s = re.sub(
            r"\b(?:ribs?'s? )?(?:outward )?radial rib relief\b|\bribs?'s? outward radial relief\b",
            "rib relief",
            s,
        )
        if f == "vase":
            s = re.sub(r"\b(lower|upper) one\b", "\\1 wall", s) if "wall" in s else s
            s = re.sub(r"^taper (?:the wall )?to (?:a )?", "", s)
            s = re.sub(r"^at (?:the )?(?:lip|rim|mouth|top),? (?:the )?upper wall", "upper wall", s)
            s = re.sub(
                r"^at (?:the )?(?:floor|foot|base|bottom),? (?:the )?lower wall", "lower wall", s
            )
            s = re.sub(
                r"^(?:at (?:the )?)(lip|rim|mouth|cavity floor|floor|base),? (?:make |keep )?(?:that |the )?(?:radial thickness|(?:radial )?wall(?: thickness)?) ",
                r"radial wall thickness at the \1 ",
                s,
            )
    if f in ("gears", "transmission", "spindle"):
        s = re.sub(
            r"\b(?:both |the two |two )?(?:bearing )?(?:journal|seat)s? diameters\b",
            "journal diameter",
            s,
        )
        s = re.sub(r"\b(?:both |common |each )?(?:gear )?bores? diameters\b", "bore diameter", s)
        s = re.sub(r"\b(?:both |each )?(?:parallel )?shafts? diameters\b", "shaft diameter", s)
        s = re.sub(r"\b(?:square )?keys? (?:widths?|side lengths?)\b", "square key side", s)
        if f == "spindle":
            s = re.sub(
                r"\b(?:axial )?face width of (?:the )?hub\b|\bhub axial face width\b",
                "hub axial width",
                s,
            )
            s = re.sub(
                r"\b(?:axial )?width of (?:the )?hub face\b|\bhub face width along the axis\b",
                "hub axial width",
                s,
            )
            s = re.sub(r"\bhub face\b(?! width)", "hub face width", s)
            if "hub" in s:
                s = re.sub(r"\bits (?:outside diameter|od)\b", "hub od", s)
        else:
            s = re.sub(r"\bgear (?:mesh )?backlash\b", "backlash", s)
            s = re.sub(
                r"\bface widths? of (?:both|each) (?:gears?|wheels?)\b", "gear face width", s
            )
    if f == "plate":
        s = re.sub(r"\b(plate )?length along x\b", "length", s)
        s = re.sub(r"\b(plate )?width along y\b", "width", s)
        s = re.sub(r"\b(?:circular|round) (?:blind )?(pocket|recess)\b", r"\1", s)
    return " ".join(s.split()).rstrip(" ,")


def _link(f, s):
    """Reduce a complete directed statement to one supported affine edge."""
    if f == "plate":
        m = re.fullmatch(
            rf"(?:always )?(?:leave|keep|retain) {_Q} (?:of )?(?:stock|metal|material) "
            r"(?:under|below|beneath) (?:the )?(?:pocket|recess)(?: regardless of plate thickness)?",
            s,
        )
        if m:
            return "depth", "thickness-" + decimal(_mm(m))
    s = _owned(f, s)
    if f == "plate":
        s = re.sub(
            r"^(?:sink|cut|machine) (?:the )?(?:blind )?(?:pocket|recess) to ",
            "pocket depth is ",
            s,
        )
    if f in ("gears", "transmission"):
        s = s.removesuffix(" on both gears")
        s = re.sub(r"^(?:size|make) (?:each|both) bores? to exceed ", "bore diameter exceeds ", s)
        if "in diameter than" in s:
            s = re.sub(
                r"\b(?:both |the )?(?:gear )?(bores|shafts)\b(?! diameter)",
                lambda m: m[1][:-1] + " diameter",
                s,
            )
    if f in ("transmission", "spindle"):
        s = re.sub(
            r"^(?:make |size )?(?:(?:the|each) )?(?:square )?keys? (?:to )?a width of ",
            "key width is ",
            s,
        )
        s = re.sub(r"^(?:make |size )?(?:the )?square keys? (.+) in width$", r"key width is \1", s)
    if f in ("transmission", "gears"):
        s = re.sub(r"^turn (?:the )?shafts to a diameter ", "shaft diameter is ", s)
    if f == "spindle":
        s = re.sub(r"^give (?:the )?hub an? (outside diameter|axial width) ", r"hub \1 is ", s)
    if f == "spindle" and "in diameter than" in s:
        s = re.sub(
            r"\b(?:both )?(?:bearing )?(?:journals|seats)\b(?! diameter)", "journal diameter", s
        )
    if f == "plate":
        s = re.sub(
            r"^(?:make |keep )?(?:the )?plate (" + NUM + r" (?:mm|cm)) longer than it is wide$",
            r"length is \1 longer than width",
            s,
        )
        s = re.sub(
            r"^(?:keep )?(?:the )?pocket ("
            + NUM
            + r" (?:mm|cm)) shallower than (?:the )?plate is thick$",
            r"pocket depth is \1 shallower than thickness",
            s,
        )
        s = re.sub(r"^((?:twice|half) .+) in thickness$", r"thickness is \1", s)
    s = re.sub(
        r"^(?:with|(?:link (?:the|these) dimensions |for (?:diameters|thickness) )?us(?:e|ing)) (?=\w+(?: \w+)? *=)",
        "",
        s,
    )
    s = re.sub(
        r"\b(add|subtract) (.+?) (to|from) (.+?) to (?:get|give|produce|obtain) ",
        r"\1 \2 \3 \4 for ",
        s,
    )
    s = re.sub(r"\b(?:remains|kept|set) (?:equal to|at) ", "is ", s)
    s = re.sub(r"^(?:please |i need |i want |i'd like )", "", s)
    s = re.sub(
        r"^(?:always )?(?:constrain|maintain|hold|keep|make|set|let|size|drive|derive|choose) (?:always )?",
        "",
        s,
    )
    s = re.sub(r"^for (.+?),? (?:always )?(add|subtract) ", r"for \1 \2 ", s)
    s = re.sub(r"^for (.+?),? (?:take|use) ", r"\1 = ", s)
    s = re.sub(
        r"\b(?:tied to|linked to|scale[s]? as|is to be|to stay at|to be|matched to|maintained at|should equal|equals?) ",
        "is ",
        s,
    )
    s = re.sub(r"\b(?:with a positive offset of|,? *adding) ", "plus ", s)
    s = re.sub(r"\b(?:with a negative offset of|,? *subtracting) ", "minus ", s)
    s = re.sub(r"\b(?:factor of two times|two times|2 times) ", "twice ", s)
    s = re.sub(r"\b(?:is |be )?(?:exactly )?(?:50 ?% of|0\.5 times) ", "half ", s)
    s = re.sub(r"\b(?:is |be )?(?:exactly )?200 ?% of ", "twice ", s)
    s = re.sub(r" (?:exactly|when resized|whenever it changes)$", "", s)
    s = s.replace(" , ", ", ")
    if s.endswith(" and keep them equal"):
        edge = dim._equation(f, s.removesuffix(" and keep them equal"))
        if edge and edge.operation == "copy":
            return edge.target, edge.binding
        return
    if edge := dim._equation(f, s):
        return edge.target, edge.binding


def _measurement(f, s):
    """Match one quantity with an explicit role, orientation and unit."""
    if f == "plate":
        spec = {
            "length": rf"{_Q} long(?: (?:on|along) x)?",
            "diameter": rf"(?:size |cut )?(?:the )?(?:pocket|recess) (?:to )?{_Q} in diameter",
            "width": rf"{_Q} wide(?: (?:on|along) y)?",
            "thickness": rf"{_Q} thick(?: (?:stock|plate|blank))?",
            "depth": rf"(?:cut down {_Q}(?: from the top(?: surface)?)?)",
        }
        s = re.sub(r"^(?:size|make) (?:it|the plate) (?:to )?", "", s)
        for k, axis in [("length", "x"), ("width", "y")]:
            if k in s:
                s = re.sub(r" (?:along|on) " + axis + "$", "", s)
        if value := equations._literal(f, s):
            return value
    elif f in ("gears", "spindle", "transmission"):
        spec = {
            "shaft": rf"(?:main )?shafts? (?:to |of |are |is )?{_Q} (?:in )?diameter",
            "bore": rf"(?:gear )?bores? (?:to |of |are |is )?{_Q} (?:in )?diameter",
            "face": rf"{_Q} (?:axial )?face width",
            "key": rf"{_Q} square keys?(?: under the hub)?",
        }
        s = re.sub(r"^(?:ream|turn|fit) ", "", s)
        if "key" in FIELDS[f] and (
            m := re.fullmatch(rf"{_ARTICLE}(?:square )?keys? (?:must be |is |are ){_Q} wide", s)
        ):
            return "key", decimal(_mm(m))
    else:
        spec = {
            "floor": rf"(?:solid )?floor (?:is |should be )?{_Q} thick",
            "wall": rf"{_Q} (?:thick )?radial wall",
        }
    for k, pattern in spec.items():
        if k in FIELDS[f] and (m := re.fullmatch(_COMMAND + _ARTICLE + pattern, s)):
            return k, decimal(_mm(m))


def _read(f, q):
    """Controlled additions must cover every clause and retain qualifiers."""
    if equations._STOP.search(q) or equations._QUALIFIER.search(q) or _UNCLEAR.search(q):
        return
    s = relations._plain(q)
    if "radius" in s:
        if result := _radius(f, s):
            return [result]
        return
    if f in ("spindle", "transmission") and "keyway" in s:
        fit = requirements.literal(f, q)
        if fit and fit.field == "gap" and fit.convention:
            return [("gap", fit.value)]
    if dim._qualified(q) or dim._indirect(f, q):
        return
    s = _clause(f, s)
    if f == "vase" and (wall := _station(s)):
        return [wall]
    if f in ("gears", "transmission", "spindle"):
        candidate = requirements.literal(f, q)
        if candidate and candidate.field != "gap":
            return [(candidate.field, candidate.value)]
    if items := _list(f, s):
        return items
    if n := _measurement(f, s):
        return [n]
    if count := _counts(f, s):
        return count
    if edge := _link(f, s):
        return [edge]
    if value := equations._literal(f, _owned(f, s)):
        return [value]


def _list(f, s):
    """Expand unit-bearing lists only with matched arity and explicit order."""
    if f == "vase":
        m = re.fullmatch(
            rf"(?:taper (?:the )?|the |shell it so the )?(?:radial )?wall(?: thickness)?(?: radially)? (?:tapers? )?from ({NUM}) (mm|cm) (?:thick )?at (?:the )?(?:(?:cavity|inner|inside) )?(?:floor|bottom|base)(?: of the cavity)? to ({NUM}) (mm|cm) (?:thick )?at (?:the )?(?:lip|rim|mouth|top)",
            s,
        )
        if m:
            return [
                (k, decimal(Fraction(n) * LENGTH_UNITS[u]))
                for k, n, u in (("lower", m[1], m[2]), ("upper", m[3], m[4]))
            ]
    if f in ("vase", "ornament"):
        m = re.fullmatch(
            r"(?:the )?(?:mean )?(foot|waist|shoulder|mouth) and (foot|waist|shoulder|mouth) (?:outside )?diameters are ("
            + NUM
            + r") (mm|cm) and ("
            + NUM
            + r") (mm|cm),? respectively",
            s,
        )
        if m and m[1] != m[2]:
            return [
                (m[1], decimal(Fraction(m[3]) * LENGTH_UNITS[m[4]])),
                (m[2], decimal(Fraction(m[5]) * LENGTH_UNITS[m[6]])),
            ]
    if f in ("gears", "transmission"):
        role = (
            r"(?:the )?(driver|driven|driving|input|output|follower)(?: (?:spur )?(?:gear|wheel))?"
        )
        paired = re.fullmatch(
            r"(?:cut |put |use |i want )?(\d{1,6}) teeth on "
            + role
            + r" and (\d{1,6})(?: teeth)? on "
            + role,
            s,
        )
        if paired:
            keys = [
                "driver" if a in ("input", "driver", "driving") else "driven"
                for a in paired.group(2, 4)
            ]
            if len(set(keys)) == 2:
                return list(zip(keys, paired.group(1, 3), strict=True))
        m = re.fullmatch(
            r"(?:give |set )?"
            + role
            + r" and "
            + role
            + r" (\d{1,6}) and (\d{1,6}) teeth,? respectively",
            s,
        )
        if m:
            keys = [
                "driver" if a in ("input", "driver", "driving") else "driven" for a in m.group(1, 2)
            ]
            if len(set(keys)) == 2:
                return list(zip(keys, m.group(3, 4), strict=True))


def _scan(book, span):
    q, f = span.quote, book.family
    require(len(q) <= 768)
    if dim._qualified(q) and re.search(
        r"\b(?:term|word|alias|means|refers? to|last|previous|preceding|all|everything|entire)\b",
        q,
        re.I,
    ):
        book.block(span, "qualified statement", set())
        return
    if _UNCLEAR.search(q) or re.search(
        r"\b(?:as much as|until|provided that|but only|on condition|plus or minus)\b", q, re.I
    ):
        book.block(span, "uncertain measurement", dim._scope(f, q))
        return
    s = relations._plain(q)
    if (
        (
            f == "plate"
            and re.search(
                r"\b(?:(?:each|both|another|second|multiple) (?:blind |circular |round )*pockets?|pockets|recesses)\b",
                s,
            )
        )
        or (
            f in ("gears", "transmission")
            and re.search(
                r"\b(?:one|only one|a single|right|left|input|output) (?:gear )?(?:shaft|bore)(?:s)?\b",
                s,
            )
        )
        or re.search(
            r"\b(?:rate of|square root|triple|fraction of|percent of|difference between|sum of|as a function|divided into|ratio of)\b",
            s,
        )
    ):
        book.block(span, "unsupported ownership or operation", dim._scope(f, q))
        return
    if re.search(r"\b(?:ignore|retract|withdraw|cancel|discard|forget)\w*\b", s) and not dim._scope(
        f, q
    ):
        book.block(span, "withdrawal", set())
        return
    if f == "plate" and "its diameter" in s:
        # Only an explicitly named pocket in the same or immediately
        # preceding sentence supplies a local antecedent.
        prev = book.spans[span.index - 2].quote if span.index > 1 else ""
        if re.search(r"\b(?:pocket|recess)\b", prev + " " + q, re.I) and not re.search(
            r"\b(?:tool|cutter|hole|boss|diameter of the plate)\b", prev + " " + q, re.I
        ):
            q = re.sub(r"\bits diameter\b", "pocket diameter", q, flags=re.I)
    if claims := _read(f, q):
        for k, b in claims:
            book.add(k, b, span.index)
        return
    if (
        not equations._STOP.search(q)
        and not equations._QUALIFIER.search(q)
        and not dim._indirect(f, q)
    ):
        parts = list(pieces(replace(span, quote=q)))
        if len(parts) > 1:
            found = [_read(f, p.quote) for p in parts]
            if all(found):
                for group in found:
                    for k, b in group:
                        book.add(k, b, span.index)
                return
    book.scan(span)


def _unread_assignment(book, span):
    """Distinguish an absent input from a present but unsupported formula.

    Sources in a successful binding can legitimately mention an unbound
    length as a driver. A separate directive without a binding cannot.
    """
    bound = {k for k, claims in book.claims.items() if any(i == span.index for _, i in claims)}
    s = dim._words(span.quote)
    mentions = dim._names(book.family, s)
    named = {k for _, _, k in mentions}
    if not named:
        return
    operation = re.search(
        r"\b(?:mean of|product of|root of|difference of|midpoint|median of|"
        r"computed|calculated|derived|depends? on|based on|relative to|proportional to|"
        r"according to|as a function|determined by|governed by|driven by|defined by)\b",
        s,
    )
    # A descriptive adjective earlier in the sentence is not an operand
    # of a later command. At least one role must follow that command.
    assignment = re.search(
        r"\b(?:assign|derive|calculate|compute|define|set|link|size|tie|make|"
        r"constrain|use|must|shall|should|is|equals?|matches?)\b",
        s[: max(start for start, _, _ in mentions)],
    )
    if operation or (not bound and len(named) > 1 and assignment):
        book.block(span, "unresolved relationship", named)


def collect(text):
    sheet = worksheet(text)
    book = dim.Ledger(sheet["family"], segment(text), sheet)
    for span in book.spans:
        try:
            _scan(book, span)
            _unread_assignment(book, span)
        except FAIL:
            book.block(span, "invalid measurement", set())
        _veto_station(book, span)
    return book
