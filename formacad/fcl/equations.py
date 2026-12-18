"""Read-only equation extraction. Names, arithmetic and evidence are separate.

No guesses from matching nominal numbers. An equation needs two distinct
length fields and a complete operator phrase, even for an equality. This
diagnostic does not check the remaining design requirements or call CAD.
"""

import re
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache

from . import relations
from .clauses import pieces
from .decision import FAIL
from .evidence_check import decimal
from .parametric import Equation
from .spec import FIELDS, TERM, UNITS, Design, literal, require
from .geometry import inspect_design
from .feasible import BOUNDS
from .worksheet import worksheet
from .ground import segment

# Nouns only. A source must identify a length, not just a component.
_EXTRA = {
    "plate": dict(
        length="overall length|long dimension|x dimension",
        width="overall width|short dimension|y dimension",
        thickness="stock gauge|gauge|z dimension",
        diameter="cut diameter|diameter of the cut",
        depth="(?:blind )?cut depth|depth of (?:the )?cut",
    ),
    "spindle": dict(
        face="(?:axial )?hub face width|axial (?:face )?width|hub (?:axial )?length|axial length of the hub",
        seat="(?:bearing )?journal (?:diameters?|od)|diameter of (?:a|each) (?:bearing )?journal",
        shaft="main diameter|shaft major diameter",
    ),
    "gears": dict(
        bore="(?:gear )?bore diameters?|diameter of (?:each|either) bore",
        shaft="(?:parallel )?shaft diameters?|diameter of both (?:parallel )?shafts",
    ),
    "ornament": dict(
        swell="radial swell at mid height(?: above the straight taper)?|mid height swell|mid height bulge",
        wall="wall gauge",
        relief="(?:outward )?rib (?:height|relief)",
    ),
    "vase": dict(
        lower="radial thickness at the (?:base|floor)|wall at the bottom",
        upper="radial thickness at the (?:rim|lip)|wall at the top",
        amplitude="flute amplitude",
    ),
}
_COMMON = {
    "key": "side of (?:each |a |the )?(?:square )?key|square key side|key cross section side",
    "shaft": "shaft diameters?",
    "gap": "total fit clearance|total diametral gap",
    "backlash": "total (?:circular|tangential) backlash at the pitch circles",
    "height": "(?:overall )?height of (?:a |the )?(?:hollow )?(?:vase|ornament|body)",
}
_STOP = re.compile(
    r"\b(?:not|never|no longer|without|don't|do not|except|unless|if|instead|maybe|or|either(?! end)|"
    r"ignore|cancel\w*|disregard|forget|discard|override|reject\w*|supersed\w*|independent\w*|"
    r"unlinked|incorrect|wrong|negate|tentative|optional|uncertain|undecided|unsure|might|"
    r"at least|at most|up to|minimum|maximum|approx\w*|roughly|about(?! the (?:mean|axis))|possibly|tolerance)\b"
    r"|[~≈±?<>≤≥]|\b\w+n['’]t\b",
    re.I,
)
_CUE = re.compile(
    r"[=+*/×÷−]|-\s*\d|\b(?:same|equal\w*|adding|subtract\w*|more|less|than|half|"
    r"twice|doubl\w*|plus|minus|match\w*|track\w*|follow\w*|exceed\w*|times|"
    r"(?<!from )below|(?<!from )above|under|shy|difference|increase\w*|decrease\w*|offset|ratio|"
    r"reduction|halv\w*|linked|copy|mirror\w*|tied|tie|fraction|quarter)\b",
    re.I,
)


@lru_cache(maxsize=12)
def _labels(family, formula):
    names = relations._patterns(family)
    result = {}
    for k in FIELDS[family]:
        if UNITS[k] != "mm":
            continue
        terms = []
        if k in _EXTRA.get(family, {}):
            terms.append(_EXTRA[family][k])
        if k in _COMMON:
            terms.append(_COMMON[k])
        if k == "face" and family != "spindle":
            terms.append("(?:gear )?face widths?")
        terms.append(names[k])
        if formula:
            terms.append(k)
        prefixes = r"(?:(?:the|that|this|a|an|its|both|each|common|shared) ){0,2}"
        if k in ("foot", "mouth", "waist", "shoulder"):
            prefixes += r"(?:(?:plain|unribbed|mean|nominal|unfluted) )?"
        result[k] = [re.compile(prefixes + r"(?:" + term + r")(?= |$)") for term in terms]
    return result


def _reduce(family, quote):
    """Replace maximal labels by slots, preserving all non-label operators."""
    if len(quote) > 512 or re.search(r"[@#]|(?<![A-Za-z])(?:MM|Mm|mM|Cm|cM|CM)(?![A-Za-z])", quote):
        return
    s = relations._plain(quote)
    s = s.translate(str.maketrans("×÷−", "*/-"))
    s = re.sub(r"([+*/=,-])", r" \1 ", s)
    s = " ".join(s.split())
    labels = _labels(family, "=" in s)
    fields, words = [], []
    while s:
        hits = {
            (m.end(), k) for k, variants in labels.items() for rx in variants if (m := rx.match(s))
        }
        if not hits:
            word, _, s = s.partition(" ")
            words.append(word)
            continue
        end, k = max(hits)
        if len(fields) >= 2 or sum(x == end for x, _ in hits) > 1:
            return
        fields.append(k)
        words.append("@")
        s = s[end:].lstrip()
    if not fields or len(set(fields)) != len(fields):
        return
    return fields, " ".join(words)


# Finite operator algebra shared by all families. Preserve operand order.
_NUM = relations._Q
_CONNECT = r"(?:(?:must|shall|should) )?(?:always )?(?:(?:is|are|be|remain|remains|stay|stays|set) )?(?:(?:to|at|as|from|follow|follows|track|tracks|equal to|equals|=) )?(?:exactly )?"
_PREFIX = r"^(?:please )?(?:always )?(?:(?:set|size|keep|drive|derive|use|make|let|hold|have|take|calculate|compute|define|specify|tie|link) )?"
_SUFFIX = (
    r"(?: ,)? (?:even after edits|on edits|when (?:resized|edited)|whenever it changes|"
    r"as (?:it changes|i resize it)|at all times|before (?:ribbing|fluting)|"
    r"and (?:keep (?:them|it) linked|(?:retain|preserve) (?:that|the) (?:relationship|link)))$"
)
_EXTRA_RULES = (
    (rf"@ {_CONNECT}@ (?:\+|plus|increased by) {_NUM}", "+"),
    (rf"@ {_CONNECT}@ (?:-|minus|less|reduced by) {_NUM}", "-"),
    (rf"@ {_CONNECT}@ (?:, )?(?:with a reduction of|by subtracting) {_NUM}", "-"),
    (rf"@ {_CONNECT}@ (?:, )?(?:with an increase of|by adding) {_NUM}", "+"),
    (rf"@ {_CONNECT}@ , (?:always )?{_NUM} less", "-"),
    (
        rf"@ {_CONNECT}(?:by )?(?:half|halving|halve|one half|half of|one half of|1 / 2 \*|0\.5 \*) @",
        "/2",
    ),
    (rf"@ {_CONNECT}(?:twice|double|doubling|2 (?:\*|x|times)) @", "*2"),
    (rf"@ {_CONNECT}@ (?:/|divided by) 2", "/2"),
    (rf"@ {_CONNECT}@ (?:\*|times) 2", "*2"),
    (rf"@ {_CONNECT}{_NUM} \+ @", "+"),
    (r"@ (?:=|to equal|is equal to|to match|match|are equal to|follows?|tracks?) @", ""),
    (r"for @ , (?:take )?(?:twice|double) @", "*2"),
    (r"for @ , (?:take )?(?:half of|half|halve) @", "/2"),
)


def _explicit_gap(quote):
    return re.search(
        r"\b(?:total|diametral|diametrical) (?:(?:fit|diametral|bore and keyway) )?(?:gap|clearance)\b",
        quote,
        re.I,
    )


def _literal(family, quote):
    """Single explicitly labelled length. A naked number never implies units."""
    reduced = _reduce(family, quote)
    if not reduced or len(reduced[0]) != 1:
        return
    (field,), s = reduced
    if field == "gap" and not _explicit_gap(quote):
        return
    s = re.sub(_PREFIX, "", s)
    match = re.fullmatch(rf"@ (?:(?:=|is|of|to|measures|at) )?{_NUM}", s)
    if match:
        return field, literal(
            decimal(Fraction(match["n"]) * (10 if match["u"].startswith("c") else 1))
        )


def read_equation(family, quote):
    """Recognize a complete directed statement. A naked pair is not an assignment."""
    if family not in FIELDS or _STOP.search(quote):
        return
    reduced = _reduce(family, quote)
    if not reduced or len(reduced[0]) != 2:
        return
    (a, b), s = reduced
    if "gap" in (a, b) and not _explicit_gap(quote):
        return
    s = re.sub(_SUFFIX, "", s)
    s = re.sub(r"\bas the rule for\b", "as", s)
    t = re.sub(_PREFIX, "", s)
    t = re.sub(r"^taper the wall to (?=@)", "", t)
    if not relations._compatible(a, b, t):
        return
    # Try the original grammar as well, so previously supported operators
    # remain subject to the same endpoint, direction and agreement checks.
    candidates = set()
    for rules, child, parent, phrase in (
        (relations._RULES, a, b, s),
        (relations._RULES, a, b, t),
        (_EXTRA_RULES, a, b, t),
        (relations._REVERSED, b, a, s),
        (relations._REVERSED, b, a, t),
    ):
        for pattern, op in rules:
            if not (match := re.fullmatch(pattern, phrase)):
                continue
            if op in ("+", "-"):
                mm = Fraction(match["n"]) * (10 if match["u"].startswith("c") else 1)
                op += decimal(mm)
            candidates.add(Equation.parse(child, parent + op))
    return next(iter(candidates)) if len(candidates) == 1 else None


def _sentence(family, span):
    if eq := read_equation(family, span.quote):
        return [eq]
    parts = list(pieces(span))
    if len(parts) < 2:
        return []
    found = []
    for p in parts:
        if eq := read_equation(family, p.quote):
            found.append(eq)
        elif _CUE.search(p.quote) or re.search(
            r"\b(?:per side|diametrally|radius|radial gap|only|provided|but)\b", p.quote, re.I
        ):
            return []
    return found


def _assignments(text, sheet):
    family = sheet["family"]
    spans = segment(text)
    veto = bool(_STOP.search(text))
    assignments = defaultdict(list)
    literals = defaultdict(set)
    suspect = set()
    for span in spans:
        try:
            edges = [] if veto else _sentence(family, span)
            if not veto and not edges and (assignment := _literal(family, span.quote)):
                k, number = assignment
                literals[k].add((number, span.index))
        except FAIL:
            edges = []
        if edges or _CUE.search(span.quote):
            suspect.add(span.index)
        for edge in edges:
            assignments[edge.target].append((edge, span))
    rows = {}
    for item in sheet["fields"]:
        k = item["field"]
        row = rows[k] = dict(field=k, owner=item["owner"], unit=item["unit"], state="unresolved")
        if "suggestion" in item and not veto:
            if item["sentence"] not in suspect and not TERM.fullmatch(item["suggestion"]):
                literals[k].add((item["suggestion"], item["sentence"]))
        if len(literals[k]) > 1:
            row.update(state="conflict")
        elif literals[k]:
            number, index = next(iter(literals[k]))
            row.update(state="literal", suggestion=number, sentence=index)
        if k in assignments:
            if len(assignments[k]) != 1 or literals[k]:
                rows[k] = dict(field=k, owner=item["owner"], unit=item["unit"], state="conflict")
                continue
            edge, span = assignments[k][0]
            row.update(
                state="equation",
                suggestion=edge.binding,
                equation=edge.record(),
                sentence=span.index,
            )
    return rows, veto


def _propagate(family, rows):
    # A cycle or conflicting endpoint cannot serve as evidence, including
    # for any dependent branch. A missing root leaves a symbolic path only.
    invalid = set()
    bounds = {
        field: tuple(Fraction(str(v)) for v in pair)
        for field, pair in zip(FIELDS[family], BOUNDS[family], strict=True)
    }
    # Intersect field limits at their common driver, even if its value is
    # missing. This never selects a value or relaxes the full CAD constraints.
    domains = dict(bounds)
    for k, row in rows.items():
        if row["state"] == "literal":
            amount = Fraction(row["suggestion"])
            low, high = domains[k]
            domains[k] = max(low, amount), min(high, amount)
    for k, row in rows.items():
        if row["state"] != "equation":
            continue
        here = k
        path = []
        value = Fraction(0)
        factor = Fraction(1)
        while rows[here]["state"] == "equation" and here not in path:
            path.append(here)
            eq = Equation(**rows[here]["equation"])
            if eq.mm:
                value += factor * Fraction(eq.mm) * (1 if eq.operation == "add" else -1)
            elif eq.operation == "double":
                factor *= 2
            elif eq.operation == "half":
                factor /= 2
            here = eq.source
        if here in path or rows[here]["state"] == "conflict":
            invalid.add(k)
            continue
        row.update(path=path + [here], scale=str(factor), offset_mm=str(value))
        low, high = domains[here]
        lo, hi = bounds[k]
        domains[here] = max(low, (lo - value) / factor), min(high, (hi - value) / factor)
        if rows[here]["state"] == "literal":
            amount = value + factor * Fraction(rows[here]["suggestion"])
            if 0 < amount < 1000000:
                row["resolved_mm"] = str(amount)
            else:
                invalid.update(path)
    invalid.update(k for k, (lo, hi) in domains.items() if lo > hi)
    for k, row in rows.items():
        if invalid.intersection(row.get("path", [])) or k in invalid:
            rows[k] = dict(field=k, owner=row["owner"], unit=row["unit"], state="conflict")
        elif row["state"] == "equation" and "resolved_mm" not in row:
            row["driver_bounds_mm"] = [str(x) for x in domains[row["path"][-1]]]
    require(set(rows) == set(FIELDS[family]))


_QUALIFIER = re.compile(
    r"\b(?:term|word|alias(?:es)?|means|meaning|stands? for|refers? to|ambiguous|"
    r"withdraw\w*|retract\w*|replac\w*|revise\w*|obsolete|invalid\w*|supersed\w*|"
    r"correction|provisional|example|alternative|hypothetical|depending|subject to|"
    r"unless|yet to|still open|undecided|unconfirmed|void|range|between limits)\b",
    re.I,
)
_REMAINDER = re.compile(
    r"\d|[=+*/×÷−%]|\b(?:add|times|less|more|larger|smaller|bigger|greater|longer|"
    r"shorter|thicker|thinner|wider|narrower|deeper|shallower|increase|reduce|"
    r"extra|additional|another|then|but|further|instead|only|except|approximately)\b",
    re.I,
)


def _contradiction(family, rows):
    """Necessary inequalities on partial inputs. Never complete the missing fields."""
    ordered = {
        "plate": [("length", "width"), ("width", "diameter"), ("thickness", "depth")],
        "gears": [("bore", "shaft")],
        "spindle": [("shaft", "seat"), ("hub", "shaft")],
        "vase": [
            ("shoulder", "foot"),
            ("shoulder", "mouth"),
            ("foot", "waist"),
            ("mouth", "waist"),
        ],
    }
    for higher, lower in ordered.get(family, ()):
        a, b = rows[higher], rows[lower]

        def resolved(row):
            return row.get(
                "resolved_mm", row.get("suggestion") if row["state"] == "literal" else None
            )

        x, y = resolved(a), resolved(b)
        if x and y:
            if Fraction(x) <= Fraction(y):
                return True
            continue
        if a.get("path", [higher])[-1] == b.get("path", [lower])[-1]:
            # All legal roots are positive. A smaller slope and no larger
            # intercept preclude the required strict ordering for every root.
            if Fraction(a.get("scale", 1)) <= Fraction(b.get("scale", 1)) and Fraction(
                a.get("offset_mm", 0)
            ) <= Fraction(b.get("offset_mm", 0)):
                return True
    if all("suggestion" in r for r in rows.values()):
        try:
            inspect_design(
                Design(family, tuple((k, rows[k]["suggestion"]) for k in FIELDS[family]))
            )
        except FAIL:
            return True
    return False


def _withhold(family, spans, rows):
    """Veto after matching so removing a conflict never enables a new assignment."""
    if _contradiction(family, rows):
        return "inconsistent dimensions"
    for span in spans:
        q = span.quote
        if _QUALIFIER.search(q):
            return "qualified request"
        try:
            if read_equation(family, q) or _literal(family, q):
                continue
            parts = list(pieces(span))
            # A qualifier after a comma can change the operator or the
            # amount. Never take a shorter clause if arithmetic is left over.
            if len(parts) > 1 and any(read_equation(family, p.quote) for p in parts):
                if any(
                    not read_equation(family, p.quote) and _REMAINDER.search(p.quote) for p in parts
                ):
                    return "partial equation"
            elif re.search(
                r"[=+*/×÷−%]|\b(?:then add|subtract|multiply|divide|raise by|lower by|increase by|decrease by)\b",
                q,
                re.I,
            ):
                return "unresolved arithmetic"
        except FAIL:
            return "unresolved arithmetic"


def _competing_claims(family, spans, rows):
    """Treat unparsed dimensional assertions as competing evidence.

    A source used in a recognized equation is not a second assignment.
    Otherwise a named length and an amount or comparison are sufficient to
    prevent reuse of that field from a different sentence. Never rank two
    assertions by their order or choose the more convenient one.
    """
    conflicts = set()
    for span in spans:
        try:
            if read_equation(family, span.quote):
                continue
        except FAIL:
            pass
        for part in pieces(span):
            try:
                if read_equation(family, part.quote):
                    continue
            except FAIL:
                pass
            if not (_CUE.search(part.quote) or re.search(_NUM, part.quote, re.I)):
                continue
            labels = _labels(family, "=" in part.quote)
            words = relations._plain(part.quote)
            words = re.sub(r"([+*/=−×÷-])", r" \1 ", words)
            words = " ".join(words.split())
            for k, variants in labels.items():
                if "suggestion" not in rows[k] or rows[k]["sentence"] == span.index:
                    continue
                if any(
                    rx.match(words, pos.start())
                    for pos in re.finditer(r"\b\w", words)
                    for rx in variants
                ):
                    conflicts.add(k)
    for k, row in rows.items():
        if conflicts.intersection(row.get("path", [k])):
            rows[k] = dict(field=k, owner=row["owner"], unit=row["unit"], state="conflict")
    return sorted(conflicts)


def review(text):
    sheet = worksheet(text)
    family = sheet["family"]
    rows, veto = _assignments(text, sheet)
    _propagate(family, rows)
    reason = "qualified request" if veto else _withhold(family, segment(text), rows)
    conflicts = [] if reason else _competing_claims(family, segment(text), rows)
    if reason:
        for k, r in rows.items():
            rows[k] = dict(field=k, owner=r["owner"], unit=r["unit"], state="withheld")
    return dict(
        status="review only",
        approved=False,
        family=family,
        withheld=bool(reason),
        reason=reason,
        competing_fields=conflicts,
        fields=list(rows.values()),
        sentences=sheet["sentences"],
    )
