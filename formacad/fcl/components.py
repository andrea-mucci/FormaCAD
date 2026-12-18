"""Index source mentions separately from the parts implied by an FCL operation.

Component names refer to schema features, not necessarily separate solids.
"Spindle" and "shaft", for example, are two names on one turning operation.
A citation from an interpreter is a proposed binding, never a part mention.
"""

import re
from collections import defaultdict
from dataclasses import dataclass

from .cardinality import CAPACITY, TERMS
from .ground import segment
from .obligations import OWNERS
from .operations import SCHEMA
from .projection import family_of
from .review import decode
from .spec import UNITS, require

# Longest compound wins. In particular a bearing seat names the journal,
# not a bearing. Resolve pronouns and counts only in the assembly grammar.
NAMES = TERMS | {
    "seat": r"(?:bearing[\s-]+)?(?:journals?|seats?)",
    "bearing": r"(?:journal[\s-]+)?bearing(?:[\s-]+envelope)?s?",
    "clip": r"(?:split[\s-]+)?(?:retaining[\s-]+)?clips?|circlips?|retaining[\s-]+rings?",
    "plate": r"plates?|slabs?|blanks?|stock",
    "pocket": r"pockets?|recess(?:es)?|cavities|depressions?|blind[\s-]+cut",
    "key": r"(?:square[\s-]+)?keys?",
    "shaft": r"(?:main[\s-]+|parallel[\s-]+)?(?:shafts?|axles?|arbo[u]?rs?)",
    "gear": r"(?:(?:external[\s-]+)?spur[\s-]+)?(?:gears?|pinions?|wheels?|gearwheels?)|driver|driven|follower|spur[\s-]+pair",
}


@dataclass(frozen=True)
class Mention:
    part: str
    sentence: int
    start: int
    end: int

    def trace(self):
        return dict(sentence=self.sentence, start=self.start, end=self.end)


def mentions(family, spans):
    """Return original character ranges. No thin-space or punctuation rewriting."""
    patterns = {part: NAMES.get(part, part + "s?") for part in CAPACITY[family]}
    for p in spans:
        matches = [
            Mention(part, p.index, p.start + m.start(), p.start + m.end())
            for part, rx in patterns.items()
            for m in re.finditer(r"\b(?:" + rx + r")\b", p.quote, re.I)
        ]
        end = p.start
        for match in sorted(matches, key=lambda x: (x.start, -x.end)):
            if match.start >= end:
                yield match
                end = match.end


def dialect(text):
    family = family_of(text)
    if family == "gears" and re.search(r"\bsplit[\s-]+retaining[\s-]+clips?\b", text, re.I):
        family = "transmission"
    return family


def inventory(text, drafts=()):
    """Read-only inventory across the six dialects, even for an incomplete request.

    Record which proposed field citations name the component created by the
    corresponding operation. A missing match is not a contradiction. A tooth
    count, for instance, can refer back to a previously named component.
    """
    spans = tuple(segment(text))
    family = dialect(text)
    found = defaultdict(list)
    for m in mentions(family, spans):
        found[m.part].append(m.trace())
    operations = []
    fields = {}
    for op in SCHEMA[family]:
        parts = [
            dict(role=name, capacity=op.count, mentions=found[name]) for name in op.creates.split()
        ]
        for k in op.fields.split():
            fields[k] = dict(owner=OWNERS[family][k], unit=UNITS[k], operation=op.object)
        operations.append(
            dict(
                verb=op.verb,
                target=op.object,
                after=op.after or None,
                components=parts,
                fields=op.fields.split(),
            )
        )
    proposals = []
    for raw in drafts:
        view = decode(raw)
        cited = {}
        if view.family == family:
            for field, _, i in view.facts:
                if 1 <= i <= len(spans):
                    op = next(o for o in operations if field in o["fields"])
                    matches = [
                        p["role"]
                        for p in op["components"]
                        if any(m["sentence"] == i for m in p["mentions"])
                    ]
                    cited[field] = dict(sentence=i, named=matches)
        proposals.append(dict(state=view.state, same_family=view.family == family, cited=cited))
    require(set(found) == set(CAPACITY[family]))
    return dict(
        family=family, operations=operations, fields=fields, proposals=proposals, approved=False
    )
