"""Partial, source-only evidence for the existing operation schema.

A mention is a lead, never sufficient to fill a dimension. A literal can be
projected only if the entire clause is covered by disjoint measurements. Preserve
dependency language and unknown qualifiers for the original verifier.
"""

import re
from dataclasses import dataclass
from fractions import Fraction

from . import basis
from .clarify import label
from .evidence_check import decimal
from .ground import segment
from .intent import LABEL, interpret
from .obligations import HINT, OWNERS, Issue
from .operations import SCHEMA
from .phrases import protect
from .projection import Projection, family_of
from .spec import FIELDS, NUM, UNITS, require
from .witness import has

QUANTITY = re.compile(rf"(?<![.\w])({NUM})\s*(mm|cm)\b")
FIT = r"clearances?|allowances?|gaps?|play"
SIDE = r"per side|(?:on )?each side"
TOTAL = r"total|diametral|diametrical"
# Only grammatical scaffolding. Negation, exclusive ownership, tolerances,
# arithmetic, counts and geometric adjectives are deliberately not connectors.
CONNECTORS = re.compile(
    r"\b(?:a|an|the|of|for|in|to|on|at|with|as|is|are|be|has|have|measures?|measuring|"
    r"should|must|shall|needs?|both|each|all|common|shared|please|"
    r"set|use|make|specify|give|fit|allow|choose|take|keep|hold|turn|put|provide|whose)\b|[:,]"
)
SHAFT = r"(?:main )?shafts?"
JOURNAL = r"(?:bearing )?(?:journals?|seats?)"
DIAMETER = r"(?:(?:outer|outside|external) )?diameters?|od"
KEY = r"square keys?"
SECTION = r"side(?: length| dimension)?|sides|width|wide|cross section"
GEAR = r"(?:gears?|wheels?)"


def owned(owner, dimension):
    return rf"(?:{owner}) (?:{dimension})|(?:{dimension}) (?:{owner})"


# Match the ordered semantic roles on either side of the magnitude. Never
# discard an object or an unrecognised modifier to get a match.
SLOTS = {
    "shaft": owned(SHAFT, DIAMETER),
    "seat": owned(JOURNAL, DIAMETER),
    "hub": owned("hub", r"(?:outer|outside|external) diameter|od"),
    "face": owned(r"hub", r"(?:axial |face )?width|face wide|face width|face span axially"),
    "bore": owned(r"(?:gear )?bores?", r"diameters?"),
    "key": rf"{KEY}|{owned(KEY, SECTION)}|square keys? along side|side square keys? cross section",
    "module": rf"module|{owned(GEAR, 'module')}",
    "backlash": r"(?:total )?(?:(?:circular|gear|mesh) )?backlash(?: (?:gear )?mesh| where teeth mesh)?|mesh total circular backlash",
    "driver": owned(r"(?:driving gear|driver(?: gear)?|input gear)", r"teeth|tooth count"),
    "driven": owned(r"(?:driven(?: gear)?|output gear|follower)", r"teeth|tooth count"),
}
GEAR_FACE = r"(?:(?:gears?|wheels?) )?face widths?|gear faces? wide|face widths? (?:gears?|wheels?)"


@dataclass(frozen=True)
class Literal:
    field: str
    quantity: str
    value: str
    convention: str = ""

    def render(self, family, choice=None):
        if self.field == "gap":
            option = self.convention or choice
            return basis.Measurement("gap", 0, self.quantity).readings()[option]
        name = (
            "hub axial width" if self.field == "face" and family == "spindle" else LABEL[self.field]
        )
        return name + " " + self.quantity


def fit_literal(family, s, q):
    """Both mating features must share one quantity in this clause alone."""
    if family not in ("spindle", "transmission") or not has(FIT, s):
        return None
    if not has("bores?", s) or not has("keyways?", s):
        return None
    # A connector must join the two objects. A per-side convention may be
    # before or after the magnitude, but cannot be local to only one object.
    if not has("and|as well as", s) or has("equal shares?|share of|shared? .* equally", s):
        return None
    if family == "spindle" and has("gears?|bores|keyways", s):
        return None
    if family == "transmission" and has("hub", s):
        return None
    owners = list(re.finditer(r"\b(?:bores?|keyways?)\b", s))
    if len(owners) != 2:
        return None
    between = s[owners[0].end() : owners[1].start()]
    if not has("and|as well as", between) or has(SIDE + "|" + TOTAL, between):
        return None
    side = re.findall(r"\b(?:" + SIDE + r")\b", s)
    total = re.findall(r"\b(?:" + TOTAL + r")\b", s)
    if len(side) + len(total) > 1:
        return None
    # Resolve the shared object before reducing the remaining roles.
    s = re.sub(r"\b(?:" + SIDE + "|" + TOTAL + r")\b", " ", s)
    s = re.sub(r"\b(?:hub|gear) (?=bores?\b)|\bof (?:the )?gears?$", " ", s)
    s = re.sub(
        r"\b(?:as well as|and|same|equal|equally|alike|share|applies|applied|fits|case)\b", " ", s
    )
    s = re.sub(r"\b(?:" + FIT + r")\b", "clearance", s)
    roles = " ".join(CONNECTORS.sub(" ", s).split())
    if not re.fullmatch(
        r"(?:clearance )?(?:bores? (?:clearance )?keyways?|keyways? (?:clearance )?bores?)(?: clearance)?",
        roles,
    ):
        return None
    convention = "total" if total else "per side" if side else ""
    mm = Fraction(q[1]) * (10 if q[2] == "cm" else 1)
    return Literal("gap", q[0], decimal(mm * (2 if side else 1)), convention)


def literal(family, quote):
    if family not in ("spindle", "transmission", "gears"):
        return None
    if not quote.isascii() or re.search(r"(?<!\w)(?:MM|Mm|mM|Cm|cM|CM)\b", quote):
        return None
    text = " ".join(quote.lower().split()).replace("per-side", "per side")
    if has(r"only|except|other|or|different|either|sole|one|single|just|both sides", text):
        return None
    q = list(QUANTITY.finditer(text))
    if not q:
        numbers = list(re.finditer(r"\b\d+\b", text))
        if len(numbers) != 1 or not has("teeth|tooth count", text):
            return None
        amount = numbers[0]
        value, unit = amount[0], "count"
    elif len(q) == 1:
        amount = q[0]
        value, unit = decimal(Fraction(amount[1]) * (10 if amount[2] == "cm" else 1)), "mm"
    else:
        return None
    s = " ".join((text[: amount.start()] + " " + text[amount.end() :]).split())
    if has("backlash|driv(?:ing|er|en)|input|output|follower", s) and has("both|each|all", s):
        return None
    if has(FIT, s):
        return fit_literal(family, s, amount) if q else None
    s = s.removeprefix("size ").removesuffix(" will do")
    if has("and|size|along the axis", s):
        return None
    if family == "spindle" and has("shafts|hubs|keys|spindles", s):
        return None
    if family != "spindle" and has("main", s):
        return None
    if has(KEY, s) and has("each side", s) and not has(r"each side of (?:the )?square key", s):
        return None
    if family == "spindle" and has("both|each|all", s) and not has(JOURNAL + "|each side", s):
        return None
    if family == "transmission" and has(KEY, s):
        # A width may apply to each gear. An instruction to mount a set of
        # keys on each shaft is a different (and unsupported) allocation.
        if has("for both gears|on each (?:gear|shaft)", s):
            if has("all|both square|keys|each square", s) or not has("width|side", s):
                return None
            s = re.sub(r"\b(?:for both gears|on each (?:gear|shaft))$", "", s)
    roles = " ".join(CONNECTORS.sub(" ", s).split())
    for k in FIELDS[family]:
        if k not in SLOTS or UNITS[k] != unit:
            continue
        pattern = GEAR_FACE if k == "face" and family != "spindle" else SLOTS[k]
        if re.fullmatch(pattern, roles):
            return Literal(k, amount[0], value)
    return None


def measurements(family, p):
    """Split only when two distinct fields consume both sides, in source order."""
    one = literal(family, p.quote)
    if one:
        return (one,)
    if family != "transmission" or len(QUANTITY.findall(p.quote.lower())) != 2:
        return ()
    splits = set()
    for sep in re.finditer(
        r",\s*(?:(?:and|while|with)\s+)?|\s+(?:and|while|with)\s+", p.quote, re.I
    ):
        left = literal(family, p.quote[: sep.start()].strip())
        right = literal(family, p.quote[sep.end() :].strip())
        if left and right and {left.field, right.field} == {"gap", "backlash"}:
            splits.add((left, right))
    require(len(splits) <= 1)
    return splits.pop() if splits else ()


@dataclass(frozen=True)
class Requirements:
    family: str
    spans: tuple
    literals: dict
    fields: dict
    problems: tuple

    def summary(self):
        return dict(family=self.family, fields=self.fields, issues=list(self.problems))

    @property
    def unresolved(self):
        return [r for r in self.fields.values() if r["state"] == "basis required"]


def check_ownership(family, spans):
    """Quantifiers must survive each route, including missing dimensions."""
    proof = Projection(family, spans)
    for p in spans:
        s = " ".join(p.quote.lower().replace("-", " ").split())
        if family in ("spindle", "transmission"):
            proof.distribution(p.index, s)
            if has(FIT, s) and has(
                r"equal shares?|share of|split(?! (?:retaining )?clips?)|divided|combined|apportioned|in aggregate|in sum|sum of|altogether|jointly|shared? equally|shared? .* equally",
                s,
            ):
                raise Issue("aggregate clearance", p.index, p.quote)
            if (
                has(KEY, s)
                and has("(?:on|for|at|to|in) each side|each side$", s)
                and not has(FIT, s)
            ):
                raise Issue("key allocation", p.index, p.quote)
        if family in ("gears", "transmission"):
            if has(r"each (?:driver|driving|input|driven|output|follower) (?:wheel|gear)", s):
                raise Issue("gear role count", p.index, p.quote)
            # A different owner can legitimately be quantified in another
            # assignment in the same sentence.
            for clause in re.split(r",|\b(?:and|while|with)\b", s):
                if has("backlash", clause) and has(
                    r"each gear|both gears|per gear|per wheel|each wheel|both wheels|backlash each|backlash .+ each$",
                    clause,
                ):
                    raise Issue("backlash is a mesh property", p.index, p.quote)
    proof.check_distribution()
    return list(proof.allocations.values())


def inspect(text):
    """Index independent obligations before selecting any complete graph.

    A field with no parsed assignment may have a candidate sentence. Distinguish
    those from absent sources so a failed parse is not a request for a new value.
    """
    spans = tuple(segment(text))
    family = family_of(text)
    operations = {k: op.object for op in SCHEMA[family] for k in op.fields.split()}
    fields = {
        k: dict(
            field=k,
            owner=OWNERS[family][k],
            operation=operations[k],
            unit=UNITS[k],
            label=label(family, k),
            state="no source",
            sources=[],
        )
        for k in FIELDS[family]
    }
    literals, problems = {}, []
    for p in spans:
        try:
            protect(family, p)
            part = interpret(family, p)
            slots = measurements(family, p)
            if slots:
                literals[p.index] = slots
            claims = {c.field for c in part.claims}
            pending = {item.field for item in basis.unspecified((p,))}
            for slot in slots:
                claims.add(slot.field)
                if slot.field == "gap" and not slot.convention:
                    pending.add(slot.field)
            for k in sorted((pending | claims) & fields.keys()):
                row = fields[k]
                row["sources"].append(p.index)
                if len(row["sources"]) > 1:
                    row["state"] = "conflicting sources"
                    problems.append(dict(index=p.index, reason="repeated assignment", field=k))
                else:
                    row["state"] = "basis required" if k in pending else "assignment"
        except (ValueError, ArithmeticError) as exc:
            problems.append(
                dict(
                    index=p.index,
                    reason=exc.category if isinstance(exc, Issue) else "unverified clause",
                )
            )
    for k, row in fields.items():
        if not row["sources"]:
            row["sources"] = [p.index for p in spans if has(HINT[k], p.quote.lower())]
            if row["sources"]:
                row["state"] = "mention only"
    return Requirements(family, spans, literals, fields, tuple(problems))
