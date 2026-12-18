"""Collect dimensional claims and unresolved references without choosing a design."""

import re
from dataclasses import dataclass
from fractions import Fraction

from . import algebra, bindings, dimensions, equations, measurement_groups, relations
from .clauses import pieces
from .decision import FAIL
from .evidence_check import LENGTH_UNITS, decimal
from .ground import segment
from .parametric import Equation
from .spec import FIELDS, NUM, TERM, require
from .worksheet import worksheet


@dataclass(frozen=True)
class Reference:
    target: str
    sentence: int
    edges: tuple[Equation, Equation]


def _edge(family, quote):
    quote = _normalized(family, quote)
    edge = algebra.read(family, quote)
    if edge:
        return edge
    items = bindings._read(family, quote)
    if items and len(items) == 1:
        target, binding = items[0]
        if TERM.fullmatch(binding):
            return Equation.parse(target, binding)


def _alternative(family, quote):
    """Expand a shared operator only over bare source names, never a partial RHS."""
    if quote.count(" or ") != 1 or quote.count("either ") > 1:
        return
    if m := re.fullmatch(r"([^()]*)\(([^()]+) or ([^()]+)\)([^()]*)", quote):
        left = m[1] + "(" + m[2].removeprefix("either ") + ")" + m[4]
        right = m[1] + "(" + m[3] + ")" + m[4]
    else:
        left, right = quote.split(" or ")
        if "either " in left:
            prefix, branch = left.split("either ")
            suffix = ""
            if m := re.fullmatch(
                r"(.+?) ((?:to get|to set|to obtain|for|by|as the base for) .+)", right
            ):
                # "double either A or B to get C": only two bare named
                # measurements can share this trailing context.
                if relations.field_name(family, branch) and relations.field_name(family, m[1]):
                    right, suffix = m[1], " " + m[2]
            left, right = prefix + branch + suffix, prefix + right + suffix
        elif m := re.fullmatch(
            r"(.+?(?: is | equals | = | must be | should be | should match | must match | to be | at ))(.+)",
            left,
        ):
            # Repeat only the assignment. Never move a local arithmetic
            # operator across "or" without an explicit group boundary.
            right = m[1] + right
    first, second = _edge(family, left), _edge(family, right)
    if (
        first
        and second
        and first.source != second.source
        and first.target == second.target
        and (first.operation, first.mm) == (second.operation, second.mm)
    ):
        return first, second


def _antecedents(book, span, s):
    """A plural or pronoun must point to a local pair, never a nearest value."""
    pattern = r"\b(?:that|this|either|one of (?:those|these|the)(?: two)?) (diameters?|dimensions?|widths?|thicknesses|thickness|measurements?|values?)\b|\b(?:it|that value|one of them|one of those two)\b"
    mentions = list(re.finditer(pattern, s))
    match = mentions[0] if len(mentions) == 1 else None
    if not match or span.index < 2:
        return
    previous = span.index - 1
    roles = [k for k, claims in book.claims.items() if any(i == previous for _, i in claims)]
    if len(roles) != 2 or previous in book.unexplained:
        return
    if any(TERM.fullmatch(v) for key in roles for v, i in book.claims[key] if i == previous):
        return
    noun = match[1] or ""
    if (
        noun.startswith("diameter")
        and not set(roles) <= relations._DIAMETERS
        or noun.startswith("thick")
        and not set(roles) <= relations._THICKNESSES
        or noun.startswith("width")
        and not set(roles) <= {"width", "face"}
    ):
        return
    edges = []
    for source in roles:
        name = relations._NAMES.get(source)
        if source == "face" and book.family == "spindle":
            name = "hub axial width"
        if (
            not name
            or not (edge := _edge(book.family, s[: match.start()] + name + s[match.end() :]))
            or edge.source != source
        ):
            return
        edges.append(edge)
    if edges[0].target == edges[1].target:
        return tuple(edges)


def _reference(book, span):
    s = relations._plain(span.quote)
    if re.search(r"(?<![A-Za-z])(?:MM|Mm|mM|Cm|cM|CM)\b", span.quote):
        return
    s = re.sub(
        r"^(?:(?:i|we) (?:have |am |are )?(?:yet to |still )?(?:decide|choose|deciding|choosing) whether )",
        "",
        s,
    )
    s = re.sub(
        r", (?:but the reference is undecided|(?:and )?i am still deciding between them|whichever we agree on later|depending on which reference we settle on)$",
        "",
        s,
    )
    s = re.sub(r"^i need (?:the )?", "", s)
    s = re.sub(
        r"^for the cent(?:er|re)d (?:circular |round )?pocket, (.+) its diameter$",
        r"\1 pocket diameter",
        s,
    )
    s = re.sub(
        r"^(?:to )?add (.+?) to (.+?) or to (.+?) for (.+)$", r"add \1 to either \2 or \3 for \4", s
    )
    s = re.sub(r"\brelief height\b", "radial relief", s)
    if " or " in s:
        edges = _alternative(book.family, s)
    else:
        edges = _antecedents(book, span, s)
    if edges:
        return Reference(edges[0].target, span.index, edges)


def _tooth_pair(s):
    role = r"(?:the )?(driver|driving|input|pinion|follower|driven|output)(?: (?:spur )?(?:gear|wheel))?"
    digits = r"([0-9]{1,6})"
    s = re.sub(r"(?<=\d)-tooth\b", " tooth", s)
    s = re.sub(
        r"^(?:(?:draw|build|model|make|design) (?:a |an )?(?:small )?(?:keyed )?(?:spur |gear )?(?:transmission|gear pair)(?: for (?:a|the) \w+)? with |specify |use |give |put |cut )",
        "",
        s,
    )
    tail = rf"(?: with (?:a )?(module of |backlash of )?({NUM}) (mm|cm)(?: (?:of )?(module|backlash))?)?"
    for pair in [
        rf"(?:a )?{digits} tooth {role} and (?:a )?{digits} tooth {role}",
        rf"{digits} teeth on {role} and {digits}(?: teeth)? on {role}",
        rf"{digits} {role} teeth and {digits} {role} teeth",
        rf"{role} (?:needs|has|takes|gets) {digits} teeth and {role} (?:needs|has|takes|gets) {digits}(?: teeth)?",
    ]:
        if not (m := re.fullmatch(pair + tail, s)):
            continue

        def name(word):
            return "driver" if word in ("input", "driver", "driving", "pinion") else "driven"

        a, b, c, d, pre, n, u, post = m.groups()
        if not a.isdigit():
            a, b, c, d = b, a, d, c
        require(name(b) != name(d))
        values = [(name(b), a), (name(d), c)]
        if n:
            require(bool(pre) != bool(post))
            values.append((post or pre.split()[0], decimal(Fraction(n) * LENGTH_UNITS[u])))
        return values


def _normalized(f, s):
    s = re.sub(r"^then ", "", s)
    s = re.sub(r"\b(?:for (?:the )?)(.+?), (add|subtract) ", r"for \1 \2 ", s)
    s = re.sub(r"\bto drive\b", "to get", s) if s.startswith(("add ", "subtract ")) else s
    if f in ("spindle", "gears", "transmission"):
        s = re.sub(r"\btotal assembly (?:gap|clearance)\b", "total clearance", s)
        s = re.sub(r"\bmesh backlash\b", "backlash", s)
        s = re.sub(
            r"\b(?:the )?width of (?:each|the) (?:square )?key\b|\b(?:a |the )?(?:square )?key with a width\b",
            "square key side",
            s,
        )
        s = re.sub(r"^fit a? ?(?=square key side)", "", s)
        s = re.sub(r"\btotal fit gap\b", "total clearance", s)
        s = re.sub(
            r"^(?:turn|machine) (?:the )?(.+? diameter) down by (.+?) from ",
            r"\1 is \2 smaller than ",
            s,
        )
        s = re.sub(r"^turn (?:the )?(?:fixed )?shafts to a diameter ", "shaft diameter is ", s)
        s = re.sub(r"^give both gears a (.+?) diameter bore$", r"bore diameter is \1", s)
        s = re.sub(r"^build in (.+?) of backlash between the teeth$", r"backlash \1", s)
        if f == "spindle" and "hub" in s:
            s = s.replace("its face width", "hub axial width")
    elif f == "vase":
        s = re.sub(r"\bmean outside\b", "mean", s)
        s = re.sub(
            r"^at the (?:top|rim|lip) reduce the wall thickness by (.+) relative to ",
            "upper wall is " + r"\1 thinner than ",
            s,
        )
        s = re.sub(r"^taper to a radial wall thickness of ", "wall thickness is ", s)
        s = re.sub(
            r"^(?:the )?(lower|upper) wall at the (floor|lip|rim) is (.+?) thick radially$",
            r"\1 wall is \3 at the \2",
            s,
        )
    elif f == "plate":
        s = re.sub(
            r"^give (?:the )?(?:cent(?:er|re)d )?(?:circular |round )?pocket(?: on top)? a diameter ",
            "pocket diameter is ",
            s,
        )
        s = re.sub(
            r"^(?:sink|take|cut) (?:the )?pocket (?:down )?("
            + NUM
            + r" (?:mm|cm))(?: into the top surface)?$",
            r"pocket depth is \1",
            s,
        )
    return s


def _read(f, q):
    if dimensions._qualified(q) or bindings._UNCLEAR.search(q):
        return
    s = bindings._clause(f, relations._plain(q))
    if f in ("gears", "transmission") and (counts := _tooth_pair(s)):
        return counts
    s = _normalized(f, s)
    if edge := algebra.read(f, s):
        return [(edge.target, edge.binding)]
    if values := bindings._read(f, s):
        return values
    if f in ("vase", "ornament"):
        m = re.fullmatch(
            r"(?:give (?:the )?body |use )?(\d+) (?:raised )?(ribs|flutes)(?: around (?:its|the) circumference)?(?: twisting through ("
            + NUM
            + r") degrees(?: in total)?)?",
            s,
        )
        if m and m[2] in FIELDS[f]:
            return [(m[2], m[1])] + ([("twist", m[3])] if m[3] else [])
        m = re.fullmatch(r"raise the ribs by " + relations._Q, s)
        if m and f == "ornament":
            return [("relief", decimal(bindings._mm(m)))]


# Do not interpret an unparsed mathematical directive as a missing literal,
# even if another clause or sentence contains a plausible number.
_MATH = re.compile(
    r"[*/×÷−%+^√]|-\s*\d|\b(?:mean of|product of|root of|sum of|difference of|average|"
    r"median|midpoint|midway|half ?way between|equidistant|interpolat\w*|weighted mean|square of|squared|cube[d]?|logarithm|ratio|times|percent|scaled? by|"
    r"(?:one |a )?(?:third|fourth|quarter|fifth|sixth|seventh|eighth|ninth|tenth)s? of|"
    r"proportional|divid\w*|multipl\w*|calculat\w*|comput\w*|function of|fraction of|"
    r"depends? on|based on|derived from|governed by|power of|larger of|smaller of)\b",
    re.I,
)


_DOUBT = re.compile(
    r"\b(?:cannot tell|unclear|ambiguous|unlabelled|unlabeled|unknown owner|missing leader|"
    r"leader (?:is )?missing|leaderless|which (?:one|part|feature|cut|component)|"
    r"callout between|note (?:sits |lies )?between|applies to which|not sure)\b",
    re.I,
)


def _unsafe_owner(family, quote):
    if _DOUBT.search(quote):
        return True
    if family == "plate":
        return re.search(
            r"\b(?:both|each|another|second|multiple|two|[2-9]|[1-9][0-9]+) (?:blind |circular |round )*(?:pocket|recess)\b|\b(?:pockets|recesses)\b",
            quote,
            re.I,
        )
    if family in ("gears", "transmission"):
        return re.search(
            r"\b(?:one|only one|a single|right|left|input|output) (?:gear )?(?:shaft|bore)s?\b",
            quote,
            re.I,
        )


def _scan(book, span):
    q, f = span.quote, book.family
    # An increment is neither a nominal length nor an unrelated literal.
    # Require a full directed edge before falling through to the worksheet.
    for fragment in pieces(span):
        if re.search(
            r"\b(?:add|subtract|increase|reduce|decrease|remove) (?:an? )?\d[\d.]*\s*(?:mm|cm|(?:milli|centi)met(?:er|re)s?)\b",
            fragment.quote,
            re.I,
        ):
            if not _edge(f, fragment.quote) and not _edge(f, q):
                book.block(span, "unsupported formula", dimensions._scope(f, q))
                return
    if values := _read(f, q):
        for k, v in values:
            book.add(k, v, span.index)
        return
    if re.search(r"\d|half|twice|doubled|equal|match", q, re.I):
        if values := measurement_groups.grouped(f, q, _read):
            for k, v in values:
                book.add(k, v, span.index)
            return
    parts = list(pieces(span))
    if len(parts) > 1 and not dimensions._qualified(q) and not bindings._UNCLEAR.search(q):
        groups = [_read(f, p.quote) for p in parts]
        if all(groups):
            for group in groups:
                for k, v in group:
                    book.add(k, v, span.index)
            return
    if _MATH.search(q) and not bindings._read(f, q):
        # A supported equation in a list may coexist with a literal that
        # only the earlier worksheet understands. Check each operator clause.
        for part in parts:
            if (
                _MATH.search(part.quote)
                and not _read(f, part.quote)
                and not bindings._read(f, part.quote)
            ):
                book.block(span, "unsupported formula", dimensions._scope(f, q))
                return
    # "derive X from Y" does not define the operator, even if a
    # literal for X appears in another sentence.
    if re.search(
        r"\b(?:from|driven by|derived|depends? on|based on)\b", q, re.I
    ) and not bindings._read(f, q):
        reduced = equations._reduce(f, algebra._normalize(f, q))
        if (
            reduced
            and len(reduced[0]) == 2
            and re.search(r"@ (?:from|driven by|derived from|depends? on|based on) @$", reduced[1])
        ):
            book.block(span, "unresolved relationship", set(reduced[0]))
            return
    bindings._scan(book, span)
    bindings._unread_assignment(book, span)


def collect(text):
    sheet = worksheet(text)
    book = dimensions.Ledger(sheet["family"], segment(text), sheet)
    references = []
    for span in book.spans:
        try:
            require(len(span.quote) <= 768)
            if _unsafe_owner(book.family, span.quote):
                book.block(
                    span,
                    "uncertain ownership or operation",
                    dimensions._scope(book.family, span.quote),
                )
                continue
            if ref := _reference(book, span):
                references.append(ref)
                continue
            _scan(book, span)
        except FAIL:
            book.block(span, "invalid measurement", set())
        bindings._veto_station(book, span)
    return book, references
