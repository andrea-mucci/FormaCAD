"""Read-only, source-local dimension review. No execution or design authorization.

Collect observations before resolving any conflicts. Never use geometric
feasibility or source order to choose a winner. Preserve a blocked graph
internally so an explicit reply can restore its original directed links.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

from . import equations as eq, relations
from .cardinality import UNSUPPORTED
from .clauses import pieces
from .decision import FAIL
from .evidence_check import LENGTH_UNITS, decimal
from .geometry import _constraints, guidance, inspect_design
from .ground import Reading, segment
from .parametric import Equation
from .spec import FIELDS, NUM, TERM, UNITS, Design, digest, expr, require
from .worksheet import worksheet

# Match measurements, not isolated magnitudes. Neither an unlabelled amount
# nor a plausible range is enough to infer a field or a unit.
_AMOUNT = re.compile(
    rf"(?<![\w.])({NUM})\s*(mm|cm|(?:centi|milli)met(?:er|re)s?|deg(?:rees?)?|°|teeth|tooth|flutes?|ribs?|bands?|cycles?)(?!\w)"
)
_COUNTS = {"flute": "flutes", "rib": "ribs", "band": "bands", "cycle": "bands"}
_LABELS = {
    "length": r"long|x length|across x",
    "width": r"wide|y width|across y",
    "thickness": r"thick",
    "diameter": r"diameter|dia|ø|⌀",
    "depth": r"deep|cut down",
    "floor": r"thick floor",
    "height": r"tall|high",
    "key": r"(?:square )?key width|wide keys?",
    "gap": r"(?:total|diametral|diametrical) (?:(?:fit|diametral) )?(?:clearance|gap)",
    "face": r"hub face(?: width)?|axial (?:face )?width|face width",
    "bore": r"bores?",
    "driver": r"driver|input(?: gear)?|driving(?: gear)?|pinion",
    "driven": r"driven(?: gear| one)?|output(?: gear)?|follower",
    "twist": r"(?:total )?(?:twist(?:ed|ing)?|rotation)",
    "swell": r"swell",
    "relief": r"(?:outward )?radial relief|ribs? (?:project|stand)s?",
    "shaft": r"diameter (?:of (?:both |the )?)?shafts?|shafts? (?:of |in )?diameter",
    "seat": r"diameter (?:of (?:both |the )?)?(?:bearing )?(?:journals?|seats?)",
    "lower": r"lower wall",
    "upper": r"upper wall",
}
_UNSAFE = re.compile(
    r"\b(?:avoid|strike|scratch|ruled out|round(?:ed|ing) (?:up|down|to)|whichever|min|max|"
    r"tentatively|around(?! (?:a|the) )|options?|somewhere|pending|left open|needs? approval|tbd|"
    r"at (?:most|least)|from below|per (?:side|flank|tooth)|each side|per gear|"
    r"normal to|clockwise|cw|inner diameter|inside diameter|over (?:the )?(?:ribs|flutes)|"
    r"peak to peak|inches|inch|thou|mils?|radius|radii)\b"
    r"|[±≈<>~]|\d\s*(?:to|[–—-])\s*\d|\d\s*(?:mm|cm)\s*(?:to|[–—-])\s*\d",
)
# Unparsed operators can turn an apparent literal into an offset or residual.
_ARITH = re.compile(
    r"[+*/×÷−%]|-\s*\d|\b(?:triple|sum|average|remainder|remaining|residual|uncut|"
    r"thicker|thinner|wider|narrower|smaller|larger|longer|shorter|deeper|shallower|"
    r"factor|proportional|triple|subtract|multiply|divide|plus|minus|halve|reduce|raise by|lower by)\b",
    re.I,
)
_SCOPE = re.compile(
    r"\b(?:"
    + UNSUPPORTED
    + r"|slots?|cut through|through cut|off.centre|off.center|chamfer\w*|fillets?)\b",
    re.I,
)


@lru_cache(maxsize=6)
def _terms(family):
    """Reuse the equation vocabulary. Match longer owned labels first."""
    base = eq._labels(family, False)
    result = {}
    for k in FIELDS[family]:
        names = [rx.pattern for rx in base.get(k, ())]
        if k in _LABELS and not (k == "face" and family != "spindle"):
            names.append(_LABELS[k])
        if names:
            result[k] = [re.compile(r"(?<!\w)(?:" + p + r")(?!\w)") for p in names]
    return result


def _names(family, s):
    matches = []
    for k, variants in _terms(family).items():
        for rx in variants:
            for m in rx.finditer(s):
                matches.append((m.start(), m.end(), k))
    # "Lower wall thickness" does not name a separate stock thickness.
    return sorted(
        {
            (a, b, k)
            for a, b, k in matches
            if not any(c <= a and b <= d and (c, d) != (a, b) for c, d, _ in matches)
        }
    )


def _words(q):
    s = relations._plain(q)
    return " ".join(re.sub(r"[:,=]", " ", s).split())


# Additional semantic cues only *withdraw* observations. In particular a
# center distance, an edge margin or a ratio constrains more than one field
# and cannot be safely interpreted as one of the nominal FCL inputs.
def _indirect(family, q):
    if family in ("gears", "transmission"):
        if re.search(r"\b(?:ratio|rpm|revolutions?|turns|speed)\b", q, re.I):
            return {"driver", "driven"}
        if re.search(r"\b(?:cent(?:er|re)s?|axes|spacing|apart)\b", q, re.I) and re.search(
            r"\d", q
        ):
            return {"driver", "driven", "module"}
    if (
        family == "plate"
        and re.search(r"\b(?:margin|edge distance|metal|material|stock|web)\b", q, re.I)
        and re.search(r"\b(?:around|sides?|edges?|remaining|left|either)\b", q, re.I)
    ):
        return {"diameter", "width", "length"}


def _scope(family, q):
    # Include weak ownership cues for blocking only. A mention, such as a
    # shaft without an axis, is not proof of any particular diameter.
    named = {k for _, _, k in _names(family, _words(q))}
    weak = dict(
        seat="journals?|seats?",
        mouth="mouth|rim|lip",
        gap="clearance|gap|keyways?",
        twist="rotation|twist",
        relief="proud|project|projection|outward",
        diameter="diameter|across",
        depth="down|deep",
        upper="rim|lip",
        lower="bottom",
    )
    return named | {
        k
        for k in FIELDS[family]
        if re.search(r"\b(?:" + k + "s?|" + weak.get(k, k) + r")\b", q, re.I)
    }


def _context(family, text, whole):
    """Attach explicit measurement bases to local labels in a list."""
    s = _words(text)
    if family in ("vase", "ornament"):
        # A list of profile diameters may put each station after its value.
        if re.search(r"\b(?:mean |outside |outer )?diameters?\b", whole, re.I):
            s = re.sub(
                r"\b(?:at|for) (?:the )?(foot|waist|shoulder|mouth|rim)\b(?! diameter)",
                r"\1 diameter",
                s,
            )
            s = re.sub(
                r"\b(foot|waist|shoulder|mouth|rim) (" + NUM + r" (?:mm|cm)) in diameter\b",
                r"\1 diameter \2",
                s,
            )
        s = re.sub(r"\b(?:axial|interlaced|interlacing) (?=(?:bands|ribs)\b)", "", s)
        s = re.sub(
            r"\b(?:before (?:ribbing|fluting)|(?:viewed |seen )?from above|under the ribs)\b", "", s
        )
        s = re.sub(
            r"\b(?:before adding (?:the )?(?:ribs|flutes)|counterclockwise (?=twist))", "", s
        )
    if family in ("transmission", "gears", "spindle"):
        s = re.sub(
            r"\b(shafts?|journals?|seats?|bores?|hub) (?:has|have) (?:an? )?((?:outside )?diameter)\b",
            r"\1 \2",
            s,
        )
        s = re.sub(
            r"\b(shafts?|journals?|seats?|bores?) (?:are|is) ("
            + NUM
            + r" (?:mm|cm)) in diameter\b",
            r"\1 diameter \2",
            s,
        )
        s = re.sub(r"\b(?:under the hub|in the transmission)\b", "", s)
        s = re.sub(
            r"\b(shafts?|journals?|seats?|bores?) of (" + NUM + r" (?:mm|cm)) diameter\b",
            r"\1 diameter \2",
            s,
        )
        s = re.sub(r"\b(?:square )?keys? (" + NUM + r" (?:mm|cm)) wide\b", r"key width \1", s)
        s = re.sub(r"\b(total (?:gap|clearance)) on (?:the )?diameters\b", r"\1", s)
        s = re.sub(r"\b(total backlash) measured (?:along|around) the pitch circle\b", r"\1", s)
        s = re.sub(r"\b(module) for (?:both|each) (?:spur )?gears?\b", r"\1", s)
    if family == "plate":
        s = re.sub(
            r"\bdiameter of (?:the )?(?:circular|round) (pocket|recess)\b", r"\1 diameter", s
        )
    return " ".join(s.split())


def _adjacent(s, names, m):
    """Bind only if a measurement has one unambiguous neighbouring role."""
    for a, b, k in names:
        if b <= m.start() and re.fullmatch(
            r"(?:(?:is|are|should be|must be|of|to|at|measures?|has|have|gets?|with|set to|is set to|is fixed at|starts at|through|exactly|of exactly))?",
            s[b : m.start()].strip(),
        ):
            yield k
        if a >= m.end() and re.fullmatch(
            r"(?:(?:in|of|at|on|for|to|the|each|both|its|a|an|in the|on the|for the|at the|of the|total|radial))?",
            s[m.end() : a].strip(),
        ):
            yield k


def _literal_candidates(s, m, names):
    n, unit = m.groups()
    if unit.rstrip("s") in _COUNTS:
        yield _COUNTS[unit.rstrip("s")], n
        return
    if unit in LENGTH_UNITS:
        kind, value = "mm", decimal(Fraction(n) * LENGTH_UNITS[unit])
    elif unit in ("teeth", "tooth"):
        kind, value = "count", n
    else:
        kind, value = "deg", n
    for k in _adjacent(s, names, m):
        if UNITS[k] != kind or (k == "gap" and not eq._explicit_gap(s)):
            continue
        yield k, value


def _equation(family, q):
    # Allow a command prefix, but never trim the tail of an operator.
    q = re.sub(r"^(?:maintain|use the equations?|apply|with) ", "", q, flags=re.I)
    if family in ("vase", "ornament") and re.search(r"\bin diameter than\b", q, re.I):
        q = re.sub(
            r"\b(foot|waist|shoulder|mouth|rim)\b(?! diameter)", r"\1 diameter", q, flags=re.I
        )
    q = re.sub(
        r"\bface width of (?:both|each) (?:gears?|wheels?)\b", "gear face width", q, flags=re.I
    )
    q = re.sub(r"\b(axial )?face width of the hub\b", "hub face width", q, flags=re.I)
    q = re.sub(r"\bhub's axial face width\b", "hub face width", q, flags=re.I)
    if family in ("gears", "transmission"):
        q = re.sub(r"\bgear face\b(?! width)", "gear face width", q, flags=re.I)
        if re.search(r"\bin diameter than\b", q, re.I):
            q = re.sub(r"\b(shaft|bore)\b(?! diameter)", r"\1 diameter", q, flags=re.I)
    if family == "plate":
        q = re.sub(r"\b(length along x|width along y)\b", lambda m: m[1].split()[0], q, flags=re.I)
        q = re.sub(r"^take the cut down to ", "pocket depth is ", q, flags=re.I)
    if "key" in FIELDS[family]:
        q = re.sub(r"\b(?:square )?key width\b", "square key side", q, flags=re.I)
    return eq.read_equation(family, q)


def _qualified(q):
    return (
        eq._STOP.search(q)
        or eq._QUALIFIER.search(q)
        or _UNSAFE.search(q.lower())
        or re.search(r"(?<![a-zA-Z])(?:MM|Mm|mM|Cm|cM|CM)(?![a-zA-Z])", q)
    )


@dataclass
class Ledger:
    family: str
    spans: list
    sheet: dict
    claims: dict = field(default_factory=lambda: defaultdict(set))
    withheld: set = field(default_factory=set)
    warnings: set = field(default_factory=set)
    unexplained: set = field(default_factory=set)

    def add(self, k, value, index):
        require(k in FIELDS[self.family])
        self.claims[k].add((expr(k, value), index))

    def block(self, span, reason, fields):
        self.warnings.add((span.index, reason))
        self.withheld.update(fields or FIELDS[self.family])

    def scan(self, span):
        f, q = self.family, span.quote
        require(len(q) <= 768)
        named = _scope(f, q)
        if re.search(r"\d,\d|\d\s*[x×]\s*\d", q, re.I):
            self.block(span, "ambiguous number or dimension list", named)
            return
        if q.count("=") > 1 and any(p.quote.count("=") > 1 for p in pieces(span)):
            self.block(span, "chained assignment", named)
            return
        if _qualified(q):
            # A bare retraction or a redefinition of terms has no reliable scope.
            global_scope = re.search(
                r"\b(?:term|word|alias|means|refers? to|last|previous|preceding|all|everything|entire)\b",
                q,
                re.I,
            )
            self.block(span, "qualified statement", set() if global_scope else named)
            return
        if linked := _indirect(f, q):
            self.block(span, "unverified derived requirement", linked | named)
            return
        if f == "plate" and re.search(
            r"\b(?:(?:plate|stock|blank|slab|outside|outer) diameter|diameter of (?:the )?(?:plate|stock|blank|slab)|tools?|cutter\w*|end ?mills?|drills?|holes?|fasteners?|boss(?:es)?)\b",
            q,
            re.I,
        ):
            self.block(span, "uncertain pocket owner", named | {"diameter"})
            return
        # "Bore and keyway" can name two consumers of one explicit
        # clearance, not two independent coordinate clauses.
        if (
            f in ("spindle", "transmission")
            and re.search(r"\b(?:gap|clearance)\b", q, re.I)
            and re.search(r"\bkeyways?\b", q, re.I)
        ):
            amounts = list(_AMOUNT.finditer(_words(q)))
            if (
                len(amounts) == 1
                and eq._explicit_gap(q)
                and "diameter" in q.lower()
                and not _ARITH.search(q)
                and not eq._CUE.search(re.sub(r"\b(?:the )?same total\b", "total", q, flags=re.I))
            ):
                n, unit = amounts[0].groups()
                if unit in LENGTH_UNITS and not named - {"gap", "key"}:
                    self.add("gap", decimal(Fraction(n) * LENGTH_UNITS[unit]), span.index)
                    return
        if edge := _equation(f, q):
            self.add(edge.target, edge.binding, span.index)
            return
        fragments = list(pieces(span))
        # Worksheet edges already have disambiguated source offsets. Use
        # them only within their own fragment, never for a missing quantity.
        prior = [
            r
            for r in self.sheet["fields"]
            if r.get("sentence") == span.index and not TERM.fullmatch(r["suggestion"])
        ]
        edges = []
        literals = []
        unbound = []
        unparsed = set()
        for p in fragments:
            text = p.quote
            if edge := _equation(f, text):
                edges.append(edge)
                continue
            s = _context(f, text, q)
            names = _names(f, s)
            amounts = list(_AMOUNT.finditer(s))
            single = eq._literal(f, text)
            if single:
                literals.append(single)
                continue
            if (
                f == "vase"
                and len(amounts) == 2
                and re.fullmatch(
                    r"(?:taper (?:the )?)?(?:radial )?wall(?: thickness)?(?: radially)? from "
                    + NUM
                    + r" (?:mm|cm) at (?:the )?(?:(?:inner|cavity) )?(?:floor|bottom|base) to "
                    + NUM
                    + r" (?:mm|cm) at (?:the )?(?:lip|rim|mouth|top)",
                    s,
                )
            ):
                for k, amount in zip(("lower", "upper"), amounts, strict=True):
                    n, unit = amount.groups()
                    literals.append((k, decimal(Fraction(n) * LENGTH_UNITS[unit])))
                continue
            if (
                _ARITH.search(text)
                or eq._CUE.search(s)
                or re.search(r"\d", _AMOUNT.sub("", s))
                and amounts
            ):
                self.block(span, "unparsed comparison", named)
                return
            if (
                f in ("gears", "transmission")
                and len(amounts) == 1
                and amounts[0].groups()[0] == "20"
                and amounts[0].groups()[1] in ("degree", "degrees", "°", "deg")
                and "pressure angle" in s
            ):
                continue
            fallback = [r for r in prior if p.start <= r["absolute"] < p.end]
            if (
                len(amounts) > 1
                and re.search(r"\b(?:to|between|through)\b", s)
                and len({k for _, _, k in names}) < 2
            ):
                unbound.append(text)
                unparsed.update(_scope(f, text))
                continue
            for m in amounts:
                candidates = set(_literal_candidates(s, m, names))
                if len(candidates) == 1:
                    k, v = candidates.pop()
                    literals.append((k, v))
                elif (
                    not candidates
                    and len(amounts) == len(fallback) == 1
                    and not re.search(r"[=+*/]", text)
                ):
                    item = fallback[0]
                    literals.append((item["field"], item["suggestion"]))
                else:
                    unbound.append(text)
                    unparsed.update(_scope(f, text))
            if not amounts and re.search(r"\d|=", text):
                unbound.append(text)
                unparsed.update(_scope(f, text))
            if not amounts and eq._REMAINDER.search(text) and edges:
                unbound.append(text)
        if edges and unbound:
            self.block(span, "partial equation", named)
            return
        for edge in edges:
            self.add(edge.target, edge.binding, span.index)
        for k, v in literals:
            self.add(k, v, span.index)
        if unbound:
            self.unexplained.add(span.index)
            # Never let a recognised assignment win against a different
            # unparsed claim on the same measurement.
            for fragment in unbound:
                if not _scope(f, fragment):
                    unparsed.update(named or FIELDS[f])
            self.withheld.update(unparsed)


def _collect(text):
    sheet = worksheet(text)
    book = Ledger(sheet["family"], segment(text), sheet)
    for p in book.spans:
        try:
            book.scan(p)
        except FAIL:
            book.block(p, "invalid measurement", set())
    return book


def _blank(row, state):
    return dict(field=row["field"], unit=row["unit"], owner=row["owner"], state=state)


def _resolve(book, answer=None):
    rows = {}
    disputes = {}
    for item in book.sheet["fields"]:
        k = item["field"]
        row = rows[k] = _blank(item, "unresolved")
        claims = sorted(book.claims[k], key=lambda pair: (pair[1], pair[0]))
        if k in book.withheld:
            row.update(state="withheld")
            continue
        if answer and k == answer[0]:
            row.update(state="literal", suggestion=answer[1], sentence=len(book.spans) + 1, turn=2)
            continue
        if len({v for v, _ in claims}) > 1:
            disputes[k] = claims
            row.update(state="disputed", sources=sorted({i for _, i in claims}))
        elif claims:
            v, i = claims[0]
            row.update(state="literal", suggestion=v, sentence=i)
            if TERM.fullmatch(v):
                row.update(state="equation", equation=Equation.parse(k, v).record())
    eq._propagate(book.family, rows)
    return rows, disputes


def _question(book, rows, disputes, text):
    missing = [k for k, r in rows.items() if "suggestion" not in r]
    if len(missing) != 1 or book.warnings or book.unexplained or _SCOPE.search(text):
        return
    k = missing[0]
    if UNITS[k] != "mm" or rows[k]["state"] not in ("unresolved", "disputed"):
        return
    alternatives = sorted({v for v, _ in disputes.get(k, [])})
    if alternatives and (len(alternatives) != 2 or any(TERM.fullmatch(v) for v in alternatives)):
        return
    facts = tuple((a, r["suggestion"], r["sentence"]) for a, r in rows.items() if a != k)
    limits = guidance(Reading(book.family, tuple(book.spans), facts, k))
    noun = relations._NAMES[k] if k != "face" or book.family != "spindle" else "hub axial width"
    if k == "gap":
        noun = "total diametral and keyway clearance"
    prompt = f"What is the {noun} in mm?"
    if alternatives:
        lo, hi = Fraction(limits["minimum"]), Fraction(limits["maximum"])
        if not any(lo <= Fraction(v) <= hi for v in alternatives):
            return
        prompt = f"Which {noun} did you intend, {' mm or '.join(alternatives)} mm? {limits['hint']}"
    return dict(
        field=k,
        owner=rows[k]["owner"],
        unit="mm",
        prompt=prompt,
        kind="conflict" if alternatives else "missing",
        claims=[dict(value=v, sentence=i) for v, i in disputes.get(k, [])],
        choices=alternatives,
        limits=limits,
        affected=limits["affected"],
    )


def _inconsistent(family, rows):
    """Localize failed nominal inequalities to participating dimensions.

    Each margin is affine in a single field with the others held fixed.
    The gear module/count product has positive factors. Probe each input
    at positive values to recover the support of a violated inequality.
    Never resolve an unknown value from these probes.
    """
    known = {}
    for k, r in rows.items():
        if r["state"] == "literal":
            known[k] = Fraction(r["suggestion"])
        elif "resolved_mm" in r:
            known[k] = Fraction(r["resolved_mm"])
    values = {k: known.get(k, Fraction(1)) for k in rows}
    bad = {
        name: m
        for name, m, strict, _ in _constraints(family, values)
        if m < 0 or (strict and m == 0)
    }
    if not bad:
        return set()
    support = {name: set() for name in bad}
    for k in rows:
        for name, m, _, _ in _constraints(family, values | {k: values[k] + 1}):
            if name in bad and bad[name] != m:
                support[name].add(k)
    roots = {
        p
        for fields in support.values()
        if fields <= known.keys()
        for k in fields
        for p in rows[k].get("path", [k])
    }
    return {k for k, r in rows.items() if roots.intersection(r.get("path", [k]))}


def _result(book, text, answer=None):
    rows, disputes = _resolve(book, answer)
    try:
        question = None if answer else _question(book, rows, disputes, text)
    except FAIL:
        question = None
    # Keep the original equations for a possible second turn. Do not display
    # a dependent as settled while its source is disputed or withdrawn.
    blocked = set(disputes) | book.withheld
    for k, r in rows.items():
        if blocked.intersection(r.get("path", [])):
            rows[k] = _blank(r, "blocked")
    for k in _inconsistent(book.family, rows):
        rows[k] = _blank(rows[k], "inconsistent")
        question = None
        require(not answer)
    if eq._contradiction(book.family, rows):
        require(not answer)
        question = None
        rows = {k: _blank(r, "inconsistent") for k, r in rows.items()}
    complete = all("suggestion" in r for r in rows.values())
    if complete:
        inspect_design(
            Design(book.family, tuple((k, rows[k]["suggestion"]) for k in FIELDS[book.family]))
        )
    if answer:
        require(complete)
    return dict(
        status="review only",
        approved=False,
        family=book.family,
        revision=digest(text),
        fields=list(rows.values()),
        question=question,
        unresolved_sentences=sorted(book.unexplained | {i for i, _ in book.warnings}),
        warnings=[dict(sentence=i, reason=reason) for i, reason in sorted(book.warnings)],
        sentences=[vars(p) for p in book.spans],
    )


def review(text):
    """First turn, without dialogue state or access to a proposed design."""
    return _result(_collect(text), text)
