"""Contract-checked paraphrases with reversible sentence and quantity references.

A component allocation is a claim about a fixed assembly, not a dimension.
Only project it after proving its product against the construction schema.
Never feed renumbered pointers to the proof engine.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field

from .cardinality import CAPACITY
from .ground import Reading, segment
from .intent import PROPERTIES, project, scope
from .mentions import AXIS, demands
from .phrases import Source
from .relations import parse_edge
from .spec import NUM, require
from .verifier import certify
from .witness import has

SIZE = rf"{NUM}\s*(?:mm|cm)"
N = r"(?:an?|one|two|three|four|\d+)"
COUNT = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4}
PART = r"(?:bearing(?: envelope)?|(?:split )?(?:retaining )?clip|(?:square )?key|(?:keyed )?(?:external )?(?:spur )?gear)s?"
PER = r"(?:per|on each|for each|on every|at each|to each)(?: of (?:the )?two)? (?:parallel )?"
ALLOCATION = re.compile(
    rf"\b({N}) ({PART})(?: (?:and|with) ({N}) ({PART}))? {PER}(shaft|gear|bearing|journal|seat)s?\b"
)
EACH = re.compile(
    rf"\b(?:each|every) (shaft|gear|bearing|journal|seat) (?:has|gets|takes|carries|uses) "
    rf"({N}) ({PART})(?: (?:and|with) ({N}) ({PART}))?\b"
)
NOUN = dict(
    bearing="bearing envelopes",
    seat="journals",
    clip="split clips",
    gear="keyed gears",
    key="square keys",
)


def family_of(text):
    """Select a dialect from the named object, never from a proposed program."""
    s = text.lower()
    families = [
        f
        for f, pattern in (
            ("plate", "plate|slab"),
            ("vase", "vase|fluted vessel"),
            ("ornament", r"ornament\w*|ribbed vessel"),
            ("spindle", "spindle"),
        )
        if has(pattern, s)
    ]
    if has("transmission|retaining clips|split clips|keyed (?:external )?spur gears?", s):
        families.append("transmission")
    elif has("spur|gear pair", s):
        families.append("gears")
    require(len(families) == 1)
    return families[0]


def equation(family, s):
    """Expand direction words only if two owned quantities consume the full expression."""
    candidate = re.sub(r"^(?:drive|derive) (.+?) from (.+)$", r"\1 is \2", s)
    candidate = re.sub(
        r"\b(?:should |must )?(?:track|follow|equal)s? (?=(?:half|twice) )", "is ", candidate
    )
    candidate = re.sub(r"\b(?:track|follow)s? (?=.+ (?:plus|minus) )", "is ", candidate)
    candidate = re.sub(
        r"\b(?:is |must be |should be )?(?:defined|set|specified) as ", "is ", candidate
    )
    candidate = re.sub(r"\b(?:is |must be )?kept at ", "is ", candidate)
    candidate = re.sub(r"\b(?:is |must be )?one half of ", "is half ", candidate)
    candidate = re.sub(r"\b(?:is |must be )?two times ", "is twice ", candidate)
    if family == "plate":

        def axis(m):
            require(m[2] == AXIS[m[1]])
            return "plate " + m[1]

        candidate = re.sub(
            r"\bplate (length|width|thickness) (?:along|in) ([xyz])\b", axis, candidate
        )
    if family in ("gears", "transmission"):
        candidate = re.sub(r"\b(?:both |the )?(?:gear )?bores\b", "common bore diameter", candidate)
        candidate = re.sub(r"\b(?:the )?shafts$", "shaft diameter", candidate)
    if family == "spindle":
        candidate = re.sub(
            r"\b(?:both |the two )?(?:bearing )?(?:seat|journal) diameters\b",
            "journal diameter",
            candidate,
        )
    if match := parse_edge(family, candidate):
        return match[2]
    return s


def component(name):
    if "bearing" in name:
        return "bearing"
    return name.split()[-1].removesuffix("s")


@dataclass
class Projection:
    family: str
    original: tuple
    events: dict = field(default_factory=lambda: defaultdict(list))
    allocations: dict = field(default_factory=dict)

    def allocate(self, index, part, owner, word):
        f = self.family
        capacity = CAPACITY[f]
        allowed = {
            "spindle": {("bearing", "seat"), ("seat", "end"), ("bearing", "end")},
            "transmission": {
                ("bearing", "shaft"),
                ("clip", "shaft"),
                ("clip", "bearing"),
                ("key", "shaft"),
                ("gear", "shaft"),
                ("key", "gear"),
                ("bearing", "end"),
                ("clip", "end"),
            },
        }
        owner = "seat" if owner == "journal" else owner
        require((part, owner) in allowed[f] and part not in self.allocations)
        owners = 2 * capacity["shaft"] if owner == "end" else capacity[owner]
        each = int(word) if word.isdigit() else COUNT[word]
        require(each * owners == capacity[part])
        if f == "transmission":
            require(capacity[part] == capacity["shaft"] * PROPERTIES[f][part + ".per_shaft"])
        self.allocations[part] = dict(
            sentence=index, part=part, each=each, owner=owner, owners=owners, total=capacity[part]
        )
        return NOUN[part]

    def distribution(self, index, s):
        # Owner cardinality is independent of the number attached to the part.
        for m in re.finditer(
            r"\b(?:each|every) of (?:the )?("
            + N
            + r") (?:parallel )?(shaft|gear|bearing|journal|seat)s?\b",
            s,
        ):
            owners = int(m[1]) if m[1].isdigit() else COUNT[m[1]]
            role = "seat" if m[2] == "journal" else m[2]
            require(CAPACITY[self.family][role] == owners)

        def replace(m):
            if m.re == EACH:
                owner, n, a, other, b = m.groups()
            else:
                n, a, other, b, owner = m.groups()
            result = self.allocate(index, component(a), owner, n)
            if b:
                result += " and " + self.allocate(index, component(b), owner, other)
            return result

        def ends(m):
            n, part, extra, other = m.groups()
            result = self.allocate(index, "seat" if "journal" in part else "bearing", "end", n)
            if other:
                result += " and " + self.allocate(index, "clip", "end", extra or "a")
            return result

        # An end of a two-shaft transmission must be scoped to each shaft.
        end = (
            r"(?: of (?:the )?(?:shaft|spindle))?"
            if self.family == "spindle"
            else r" of (?:each|every) shaft"
        )
        s = re.sub(
            rf"\b({N}) (bearing(?: envelope| journal)?|journal)(?: and (?:({N}) )?((?:split )?(?:retaining )?clip))? (?:at|on) each end{end}\b",
            ends,
            s,
        )
        s = EACH.sub(replace, ALLOCATION.sub(replace, s))
        if self.family == "spindle":
            s = re.sub(
                r"\b(journals|seats),? (?:each carrying (a|one) bearing|with (a|one) bearing apiece)\b",
                lambda m: m[1] + " with " + self.allocate(index, "bearing", "seat", m[2] or m[3]),
                s,
            )
        if self.family == "transmission":

            def key(m):
                self.allocate(index, "key", m[3], m[1])
                return m[2] + " square keys"

            s = re.sub(rf"\b({N}) ({SIZE}) square key {PER}(gear|shaft)\b", key, s)
        # A standalone statement about a proven allocation is descriptive.
        if any(a["sentence"] == index for a in self.allocations.values()) and re.fullmatch(
            r"(?:fit|use|mount|install|include) (?:bearing envelopes|split clips|journals)(?: and split clips)?",
            s,
        ):
            s = s.split(" ", 1)[1]
        return s

    def clause(self, p):
        f = self.family
        scope(f, p)
        s = p.quote.lower()
        # Manufacturing verbs are equivalent only for the corresponding
        # construction. Keep every object, dimension and qualifier in scope.
        s = re.sub(r"^(?:please )?(?:generate|construct|produce|model) (?=.+)", "design ", s)
        if f in ("spindle", "transmission"):
            s = self.distribution(p.index, s)
            s = re.sub(
                r"\b(?:width of (?:the )?square keys?|square key width)\b", "square key side", s
            )
            s = re.sub(rf"\b({SIZE}) wide square key\b", r"\1 square key", s)
            s = re.sub(
                r"\bsecure (?:the )?hub with (?=(?:an? )?[0-9.]+ mm square key\b)", "fit ", s
            )
            s = re.sub(r"\b(?:a |the )?central hub\b", "the hub", s)
            s = re.sub(
                r"\b(?:shaft|spindle) carrying (?:a |one )?hub with a cylindrical exterior\b",
                lambda m: m[0].split()[0] + " with a hub",
                s,
            )
            s = re.sub(
                r"\bbearing envelopes retained by (?:split )?(?:retaining )?clips\b",
                "bearing envelopes and split clips",
                s,
            )
            s = re.sub(
                r"\bfit bearing envelopes and retain them with split clips$",
                "bearing envelopes and split clips",
                s,
            )
        if f in ("gears", "transmission"):
            s = re.sub(rf"^use ({SIZE}) for (?:the )?radius of each shaft$", r"shaft radius \1", s)
            s = re.sub(
                rf"^(?:use|set) (?:a )?(?:gear )?module (?:of |to )?({SIZE}) for both gears$",
                r"common module \1",
                s,
            )
            s = re.sub(r"\b(?:matching|identical) bores\b", "common bores", s)
            s = re.sub(r"\b(?:both|the two) (?:gear )?bore diameters\b", "common bore diameter", s)
            s = re.sub(r"\b(?:both|the two) shaft diameters\b", "common shaft diameter", s)
            s = re.sub(
                rf"^for (?:the )?(.+?) (?:always )?subtract ({SIZE}) from (.+)$",
                r"subtract \2 from \3 for \1",
                s,
            )
            s = re.sub(
                r"\b(?:both gears use|each gear uses) (?:a )?module of ", "common gear module ", s
            )
        if f == "plate":
            s = re.sub(
                r"^(?:put|place|mill|cut) (?=(?:a |one )(?:blind |circular |round |centred |centered )*(?:pocket|recess) (?:in|on|at) (?:the )?(?:centre|center|middle) of (?:the )?top(?: face)?$)",
                "with ",
                s,
            )
            if m := re.fullmatch(
                rf"(?:give|make) (?:the )?pocket a flat bottom and set (?:the )?(?:pocket )?depth to ({SIZE})",
                s,
            ):
                self.events[p.index].append("flat pocket floor")
                s = "pocket depth " + m[1]
            s = re.sub(r"^extrude (?=.*\b(?:rectangular|rectangle)\b)", "make ", s)
            if re.fullmatch(r"(?:leave|keep) (?:the )?(?:outside |outer )?edges sharp", s):
                s = "rectangular plate"
                self.events[p.index].append("sharp stock edges")
            s = re.sub(
                rf"^(?:set|keep) (?:the )?((?:pocket|recess) (?:diameter|depth)) independently (?:to|at) ({SIZE})$",
                r"\1 \2",
                s,
            )
        if f in ("vase", "ornament"):
            s = re.sub(r"^loft (?=.*\b(?:vase|ornament|vessel)\b)", "design ", s)
            s = re.sub(r"\b(?:swollen|bulging) (?:body|profile)\b", "curved profile", s)
            s = re.sub(
                r"\bdiameters taken before (fluting|relief)\b", r"diameters measured before \1", s
            )
            s = re.sub(r"\bfull-height\b", "full height", s)
            s = re.sub(r"\b(?:as )?viewed from above\b", "seen from above", s)
            s = re.sub(r"\b(?:counter-clockwise|anti-clockwise)\b", "counterclockwise", s)
            s = re.sub(r"\b(?:the )?undecorated body\b", "the body before relief", s)
            s = re.sub(r"\bon the body itself\b", "on the body", s)
            s = re.sub(
                r"\b(?:before|prior to) adding (?:the )?(?:ribs|pattern)\b", "before relief", s
            )
            s = re.sub(r"\bkeeping (?=(?:the )?(?:upper|lower) (?:radial )?wall)", "keep ", s)
            s = re.sub(r"^widen to (?:a )?shoulder diameter of (?=[0-9])", "shoulder diameter ", s)
            if f == "ornament":
                s = re.sub(
                    r"^repeat (?:the )?(?:rib )?pattern (?:for|over) (\d+) axial cycles$",
                    r"\1 axial cycles",
                    s,
                )
                s = re.sub(
                    rf"^raise (?:the )?ribs by ({SIZE}) radially$", r"radial rib relief \1", s
                )
                s = re.sub(rf"^swell (?:the )?body radially by ({SIZE})$", r"radial swell \1", s)
        s = equation(f, s)
        if s != p.quote.lower():
            self.events[p.index].append("verified paraphrase")
        return s

    def apply(self, choice=None):
        pieces = []
        for p in self.original:
            require(not re.search(r"(?<![a-zA-Z])(?:MM|Mm|mM|Cm|cM|CM)(?![a-zA-Z])", p.quote))
            if choice and p.index == choice[0]:
                s = choice[1]
                self.events[p.index].append("conditional measurement basis")
            else:
                s = self.clause(p)
            pieces.append(s)
        require(self.events)
        self.check_distribution()
        self.view = tuple(segment("; ".join(pieces)))
        require(len(self.view) == len(self.original))
        return "; ".join(pieces)

    def check_distribution(self):
        if self.allocations:
            raw = " ".join(p.quote.lower() for p in self.original)
            require(
                not has(
                    r"only|same end|same shaft|either|extra|additional|another|single shaft|left|right|all on|one shaft|both on|input shaft|output shaft|one end",
                    raw,
                )
            )

    def restore(self, result):
        """Reattach original coordinates after checking the interpreted view."""
        require(result["status"] == "advisory")
        graph = result["coverage"]
        require(graph["family"] == self.family)
        projected = Source(self.original, self.view, self.events, {})
        evidence = result["evidence"]
        facts = tuple((k, e["binding"], e["sentence"]) for k, e in evidence.items())
        plan = Reading(self.family, self.original, facts)
        require(plan.output() == result["line"])
        for k, e in list(evidence.items()):
            evidence[k] = projected.locate(k, e)
        for row, p in zip(graph["sentences"], self.original, strict=True):
            row.update(quote=p.quote, interpretation=row["interpretation"] + self.events[p.index])
            if self.events[p.index]:
                row["interpreted_as"] = self.view[p.index - 1].quote
        graph["allocations"] = list(self.allocations.values())
        for item in self.allocations.values():
            require(graph["capacity"][item["part"]] == item["total"])
        demands(plan, graph)
        result["proof"] = plan.proof()
        result["selected"] = "contract projection"
        _, parts, bindings = project(self.family, projected.text)
        return certify(result, (self.original, parts, bindings))
