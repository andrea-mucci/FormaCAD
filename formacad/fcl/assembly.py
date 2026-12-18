"""Small, closed requirement grammar for the two keyed assemblies.

The unit of parsing is a noun group, not a whole request. One group can
supply a component, its allocation, and one owned measurement. Unconsumed
groups prevent compilation. No candidate values, CAD or answer keys here.
"""

import re
from dataclasses import dataclass
from fractions import Fraction

from . import requirements
from .cardinality import CAPACITY
from .components import dialect
from .evidence_check import decimal
from .ground import segment
from .obligations import Issue
from .phrases import protect
from .relations import parse_edge
from .spec import FIELDS, NUM, UNITS, require
from .witness import has

# The label sets are disjoint within each dialect. Counted features are
# distinguished from measurements even when a magnitude precedes a noun.
PARTS = {
    "spindle": r"(?:keyed )?spindle(?: assembly)?",
    "shaft": r"(?:(?:main|parallel|spindle) )?shafts?",
    "seat": r"(?:bearing )?(?:journals?|seats?)",
    "bearing": r"(?:matching )?(?:journal )?bearing(?: envelope)?s?",
    "hub": r"(?:(?:keyed|round|cylindrical) )?hub",
    "gear": r"(?:keyed )?(?:external |externally meshing )?(?:spur )?(?:gears?|wheels?|(?:gear )?pair)",
    "key": r"square keys?",
    "clip": r"split (?:retaining )?clips?",
}
COUNTS = dict(one=1, two=2, three=3, four=4, both=2, single=1)
PER = {
    "spindle": {"seat": {"bearing"}, "end": {"bearing", "seat"}},
    "transmission": {
        "shaft": {"key", "gear", "seat", "bearing", "clip"},
        "gear": {"key"},
        "seat": {"bearing", "clip"},
        "bearing": {"clip"},
        "end": {"bearing", "seat", "clip"},
    },
}
OWNER = r"(?:parallel )?(?:shaft|gear|bearing|journal|seat|end)"
PER_END = rf" (?:per|(?:for|on|at|to) each) (?:of (?:the )?two )?({OWNER})s?$"
PER_START = rf"^(?:(?:on|for|at) )?each (?:of (?:the )?two )?({OWNER})s? (?:has|gets|takes|needs|carries|uses|use|fit|provide) "
COMMAND = re.compile(
    r"^(?:please )?(?:i (?:need|want) |(?:make|create|design|build|model|draw|show|specify|"
    r"assemble|put|provide|add|give|use|fit|mount|include|install|machine|turn|set|allow|apply|"
    r"keep|choose|select|leave|take|match|cut|mesh) (?:me )?)?"
)
BINDER = re.compile(
    r"\b(?:of|the|a|an|in|to|is|are|be|has|have|measures?|measuring|should|must|shall|needs?|"
    r"at|each|common|shared)\b|:"
)
# Never split the two sides of a common fit.
CUT = re.compile(
    r"\s*(?:,\s*(?:and\s+)?|\b(?:with|and|using|by)\s+)(?!\s*(?:the )?(?:bores?|keyways?)\b)"
)
MEASURE = re.compile(rf"(?<![.\w])({NUM})\s*(mm|cm)\b")
TOOTH = re.compile(r"\b([0-9]{1,3})\b")
DIA = r"(?:(?:outer|outside|external) )?diameters?|od"
HUB_DIA = r"(?:outside|outer|external) diameter|od"
WIDTH = r"(?:(?:axial|face) )?width|(?:face )?wide|axial length|width along axis"
TEETH = r"teeth|tooth|tooth count"


@dataclass(frozen=True)
class Assignment:
    field: str
    value: str
    sentence: int
    # Character offset of the literal in the sentence. Equations cite the
    # entire sentence, since their number may be a scale rather than a value.
    offset: int | None = None
    literal: str = ""
    unit: str = ""
    basis: str = ""


@dataclass(frozen=True)
class Sheet:
    family: str
    spans: tuple
    allocations: tuple
    assignments: dict
    issues: tuple

    @property
    def missing(self):
        return sorted(set(FIELDS[self.family]) - self.assignments.keys())

    def summary(self):
        return dict(
            allocations=list(self.allocations),
            issues=list(self.issues),
            missing=self.missing,
            bindings={
                k: dict(
                    sentence=a.sentence,
                    basis=a.basis,
                    state="basis required" if k == "gap" and not a.basis else "bound",
                )
                for k, a in self.assignments.items()
            },
        )


def reduce_words(s):
    return " ".join(BINDER.sub(" ", s).split())


def owner_role(s):
    return s.removeprefix("parallel ").replace("journal", "seat")


def cardinality(family, role):
    return 2 * CAPACITY[family]["shaft"] if role == "end" else CAPACITY[family][role]


def fit(family, p):
    """Both mating surfaces must be joined and share one quantity."""
    s = " ".join(p.quote.lower().replace("per-side", "per side").split())
    s = re.sub(rf"^for (?:this |the )?{family},? ", "", s)
    require(not has(r"shared? equally|shared? .* equally|equal shares?", s))
    s = COMMAND.sub("", s)
    s = re.sub(r"\b(?:throughout|all)\b", " ", s)
    s = " ".join(s.split())
    slot = requirements.literal(family, s)
    require(slot and slot.field == "gap")
    (m,) = MEASURE.finditer(p.quote)
    return Assignment("gap", slot.value, p.index, m.start(), m[1], m[2], slot.convention)


def label(family, words, unit, hub_context):
    """A property belongs to one component. Full matches in either word order."""
    if unit == "count":
        words = re.sub(r"\b(?:on|externally)\b", " ", words)
        words = " ".join(words.split())
        require(family == "transmission")
        for field, role in (
            ("driver", "driver|input|driving"),
            ("driven", "driven|output|follower"),
        ):
            noun = rf"(?:{role})(?: (?:spur )?(?:gear|wheel))?"
            if re.fullmatch(requirements.owned(noun, TEETH), words):
                return field, ""
        raise ValueError("unscoped tooth count")
    for role, prop, field in (
        ("shaft", DIA, "shaft"),
        ("seat", DIA, "seat"),
        ("hub", HUB_DIA, "hub"),
        ("hub", WIDTH, "face"),
        ("gear", "module", "module"),
        ("gear", "face widths?|faces? wide", "face"),
    ):
        if role in CAPACITY[family] and re.fullmatch(requirements.owned(PARTS[role], prop), words):
            return field, role
    if re.fullmatch(
        r"(?:square keys?(?: (?:size|width|wide|side|side length|across))?|(?:width|size|side) square keys?|key square)",
        words,
    ):
        return "key", "key"
    if family == "spindle":
        if hub_context and re.fullmatch(HUB_DIA, words):
            return "hub", "hub"
        if re.fullmatch(WIDTH, words) and hub_context:
            return "face", "hub"
    else:
        if re.fullmatch(r"module|module (?:for )?(?:both )?gears", words):
            return "module", ""
        if re.fullmatch(
            r"(?:(?:gear )?face widths?|faces? wide|wide faces?)(?: (?:for |on )?(?:(?:both )?gears?|pair))?",
            words,
        ):
            return "face", ""
        if re.fullmatch(requirements.SLOTS["backlash"], words):
            return "backlash", ""
    raise ValueError("unbound dimension")


def fragments(p):
    start = 0
    for m in CUT.finditer(p.quote.lower()):
        if p.quote[start : m.start()].strip():
            yield start, p.quote[start : m.start()]
        start = m.end()
    require(p.quote[start:].strip())
    yield start, p.quote[start:]


def group(family, p, start, raw, owner, hub_context):
    """Consume one complete group, keeping the quantity's original coordinates."""
    s = " ".join(raw.lower().split())
    s = re.sub(r"(?<=[a-z0-9])-(?=[a-z])", " ", s)
    s = COMMAND.sub("", s)
    s = re.sub(r"^(?:the |a |an |its )", "", s)
    s = re.sub(r"^pair of ", "two ", s)
    if family == "spindle":
        require(not has(r"parallel|each hub|each shaft|each key|each square key", s))
    s = s.removesuffix(" to the assembly")
    if m := re.search(PER_END, s):
        require(not owner)
        owner = owner_role(m[1])
        if "of " in m[0]:
            require(cardinality(family, owner) == 2)
        s = s[: m.start()]
    if s in (
        "external mesh",
        "transmission",
        "spur transmission",
        "spur gear transmission",
        "external spur transmission",
        "keyed spur transmission",
        "external spur gear transmission",
    ):
        require(family == "transmission" and not owner)
        return None, None
    if family == "spindle" and s in ("straight keyway", "keyway"):
        require(not owner and not has("add|install", raw.lower()))
        return None, dict(
            part="keyway",
            introduction=True,
            sentence=p.index,
            each=1,
            owner=None,
            owners=1,
            total=1,
        )
    if family == "transmission":
        require(
            not has(
                r"(?:common|shared) (?:parallel |square )?(?:shaft|key)(?! (?:diameter|size|width|side))",
                s,
            )
        )
    if family == "spindle":
        s = s.removesuffix(" for the spindle")
    n = None
    if m := re.match(r"(one|two|three|four|single|both|[0-9]+) (?!mm\b|cm\b|tooth\b|teeth\b)", s):
        n = int(m[1]) if m[1].isdigit() else COUNTS[m[1]]
        s = s[m.end() :]
    q = list(MEASURE.finditer(raw))
    value = None
    if q or has(TEETH, s):
        (amount,) = q or list(TOOTH.finditer(raw))
        unit = amount[2] if q else "count"
        # Require exactly one magnitude. Count tokens have already been
        # consumed and can never be reinterpreted as sizes.
        reduced, occurrences = (MEASURE if q else TOOTH).subn(" ", s)
        require(occurrences == 1)
        words = reduce_words(reduced)
        if owner in ("shaft", "seat") and words in ("diameter", "od"):
            words = owner + " " + words
            owner = ""
        k, role = label(family, words, unit, hub_context)
        if family == "transmission" and not role and k in ("face", "module"):
            role = "gear"
        require(k in FIELDS[family])
        if k in ("driver", "driven", "backlash"):
            require(not has("both|each|shared", s))
        number = decimal(Fraction(amount[1]) * (10 if unit == "cm" else 1))
        value = Assignment(
            k,
            number,
            p.index,
            start + amount.start(),
            amount[1],
            unit,
            "diameter" if k in ("shaft", "seat", "hub") else UNITS[k],
        )
    else:
        (role,) = [k for k, rx in PARTS.items() if k in CAPACITY[family] and re.fullmatch(rx, s)]
    if owner and owner == role and value and n is None:
        # "Each gear has module ..." is a property of the owner itself.
        require(role in ("gear", "shaft") and value.field in ("face", "module", "shaft"))
        owner = ""
    if role == "gear" and has("pair", s) and not value:
        require(n is None)
        n = 2
    if not role:
        require(not owner and n is None)
        return value, None
    capacities = CAPACITY[family]
    if owner:
        require(role in PER[family][owner])
    owners = cardinality(family, owner) if owner else 1
    if n is None and owner:
        require(
            not re.search(r"\b(?:journals|seats|bearings|envelopes|clips|keys|gears|wheels)\b", s)
        )
        n = 1
    if n is None and not q and not s.endswith("s"):
        n = 1
    if n is None and q and capacities[role] > 1:
        # Distinguish an introduced single physical component from its property.
        introduced = re.search(
            r"\b(?:a|an) (?:parallel |square )?(?:[0-9.]+ *(?:mm|cm) )?(?:diameter )?(?:square )?(?:key|shaft|journal|gear)(?! (?:diameter|width|size|module|face|side|od)\b)\b",
            raw.lower(),
        )
        require(not introduced)
    if n is not None:
        if n * owners != capacities[role]:
            raise Issue("component allocation", p.index, p.quote)
    if capacities[role] == 1:
        require(not has("shafts|keys|spindles|hubs", s))
    return value, dict(
        part=role,
        introduction=bool(
            not value or (has("add|install|mount", raw.lower()) and has(r"a|an|one", raw.lower()))
        ),
        sentence=p.index,
        each=n,
        owner=owner or None,
        owners=owners,
        total=None if n is None else n * owners,
    )


def sentence(family, p):
    protect(family, p)
    require(p.quote.isascii() and len(p.quote) <= 512)
    require(not has(r"cut(?! (?:a |the )?(?:straight )?keyway)", p.quote.lower()))
    require(not re.search(r"(?<!\w)(?:MM|Mm|mM|Cm|cM|CM)\b|(?<!\w)-|-(?![a-zA-Z])", p.quote))
    if has(requirements.FIT, p.quote.lower()):
        return [fit(family, p)], []
    if edge := parse_edge(family, p.quote):
        require(edge[0] != "gap")
        return [Assignment(*edge[:2], p.index, basis="equation")], []
    bindings, parts = [], []
    owner = ""
    groups = list(fragments(p))
    attachments = {
        "spindle": {
            ("hub", "spindle"),
            ("hub", "shaft"),
            ("bearing", "seat"),
            ("key", "shaft"),
            ("key", "hub"),
        },
        "transmission": {
            ("gear", "shaft"),
            ("key", "shaft"),
            ("key", "gear"),
            ("bearing", "seat"),
            ("clip", "bearing"),
        },
    }
    for j, (start, raw) in enumerate(groups):
        # A following distribution can govern a coordinated pair of
        # component nouns. Do not spread an owner across a comma.
        local = ""
        if j + 1 < len(groups) and not owner:
            pos, next_group = groups[j + 1]
            sep = p.quote[start + len(raw) : pos].strip().lower()
            match = re.search(PER_END, next_group.lower())
            if (
                sep == "and"
                and match
                and "of " not in match[0]
                and not re.search(PER_END, raw.lower())
                and not MEASURE.search(raw)
            ):
                local = owner_role(match[1])
        if prefix := re.match(PER_START, raw.lower()):
            require(not owner)
            owner = owner_role(prefix[1])
            if "of " in prefix[0]:
                require(cardinality(family, owner) == 2)
            start += prefix.end()
            raw = raw[prefix.end() :]
        # Directional mounting is a relation between two groups, not
        # an ignorable word. Preserve the target's own count and dimensions.
        link = re.search(
            r"\s+on (?!each |both |(?:the )?(?:input|output|driven|driver|driving)\b)", raw.lower()
        )
        chunks = [(start, raw)]
        if link:
            chunks = [(start, raw[: link.start()]), (start + link.end(), raw[link.end() :])]
        before = len(parts)
        for pos, chunk in chunks:
            contextual = bool(parts and parts[-1]["part"] == "hub")
            assignment, part = group(family, p, pos, chunk, local or owner, contextual)
            if assignment:
                bindings.append(assignment)
            if part:
                parts.append(part)
        if link:
            a, b = parts[before:]
            require((a["part"], b["part"]) in attachments[family])
            a["mounted_on"] = b["part"]
    return bindings, parts


def analyse(text):
    """A failed sentence contributes no claims. Keep independent successes for review."""
    spans = tuple(segment(text))
    family = dialect(text)
    require(family in PER)
    facts, allocations, issues = {}, [], []
    counted = set()
    for p in spans:
        try:
            bindings, parts = sentence(family, p)
            # Do not let an extra unnumbered noun disappear into a fixed
            # capacity. Property references do not introduce new parts.
            prior = {a["part"] for a in allocations}
            for part in parts:
                role = part["part"]
                if part["introduction"] and role in prior:
                    raise Issue("repeated component", p.index, p.quote)
                prior.add(role)
            new_counts = [part["part"] for part in parts if part["total"] is not None]
            if len(new_counts) != len(set(new_counts)) or not counted.isdisjoint(new_counts):
                raise Issue("repeated allocation", p.index, p.quote)
            fields = {item.field for item in bindings}
            if len(bindings) != len(fields) or fields & facts.keys():
                raise Issue("duplicate assignment", p.index, p.quote)
            counted.update(new_counts)
            allocations.extend(parts)
            facts.update({item.field: item for item in bindings})
        except (ValueError, ArithmeticError, KeyError) as e:
            issues.append(
                dict(
                    sentence=p.index,
                    reason=e.category if isinstance(e, Issue) else "unverified group",
                )
            )
    return Sheet(family, spans, tuple(allocations), facts, tuple(issues))
