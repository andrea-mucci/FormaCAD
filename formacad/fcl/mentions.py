"""Index physical objects independently of proposed bindings, including implicit operations."""

import re
from collections import defaultdict

from .obligations import Issue
from .operations import SCHEMA
from .spec import TERM, require
from .witness import has

NOUNS = {
    "plate": (r"plates?|slabs?|blanks?|stock", r"recess(?:es)?|pockets?|blind cut"),
    "gears": (
        r"gear\w*|wheels?|pinion|teeth|spur",
        r"bores?",
        r"shafts?|axles?|arbo[u]?rs?",
        r"mesh\w*|backlash",
    ),
    "spindle": (
        r"spindle|shafts?",
        r"seats?|journals?",
        r"bearings?|envelopes?",
        r"hubs?",
        r"bore|keyway|allowance|gap|play|clearance",
        r"keys?",
    ),
    "transmission": (
        r"spur|gear\w*|teeth|pinion|wheels?",
        r"shafts?|axles?",
        r"bores?|keyways?|allowance|gap|play|clearance",
        r"keys?",
        r"journals?|bearings?|seats?|envelopes?",
        r"clips?|retaining rings?",
        r"mesh\w*|backlash",
    ),
    "ornament": (
        r"ornament\w*|vessels?|pots?|profile|foot|mouth|rim|bulge|swell",
        r"floor|base|wall\w*|shell",
        r"rib\w*|relief|twist|axial (?:cycles?|bands?)",
    ),
    "vase": (
        r"vase|vessel|profile|foot|waist|shoulder|mouth|rim",
        r"floor|base|wall\w*|shell",
        r"flut\w*|amplitude|twist",
    ),
}

BAD_SURFACE = r"on (?:its |the )?(?:underside|back|side|bottom|lower face)|through the (?:plate|stock)|across (?:its |the )?flutes|sloping (?:wall|face)|solid (?:bore|hub bore)|square (?:pocket|recess)|circular (?:plate|key)|rectangular (?:bore|key)|hollow (?:gear|shaft)|raised (?:base|floor|foot|rim|shoulder|lip)|open (?:floor|base|bottom)|straight (?:walls?|body)|thin (?:floor|lip)|flat (?:teeth|rim|shoulder)|single (?:tooth|flute|rib)|(?:teeth|bores?|keyways?|shafts?|flutes?|ribs?) (?:with|of) (?:different|unequal)"

LABELS = {
    "gears": r"slots?|bore relief|key\w*|sleeve|cross shaft|hub",
    "plate": r"rim|tooth|teeth|keyway|bore|shaft|journal|raised|cut (?:a |an )?square|square cut|boss",
    "transmission": r"plain bores?|smooth bores?|unkeyed|unrestrained|free running|shaft relief|bearing bore",
    "spindle": r"split hub|bearing bore|internal hub diameter|hub inside diameter|raised (?:key|hub)",
    "vase": r"tooth|teeth|pocket|recess|bore|crossing|open bottom|flat sides?|flat faces?",
    "ornament": r"tooth|teeth|pocket|recess|bore|open bottom|flat sides?|flat faces?",
}


def demands(plan, receipt):
    f = plan.family
    nodes = receipt["operations"]
    cues = NOUNS[f]
    require(len(nodes) == len(cues) == len(SCHEMA[f]))
    seen = defaultdict(list)
    for p, row in zip(plan.spans, receipt["sentences"], strict=True):
        s = p.quote.lower().replace("-", " ")
        if has(BAD_SURFACE + "|" + LABELS[f], s):
            raise Issue("incompatible feature", p.index, p.quote)
        conventions(
            f,
            p,
            [k for k, b, i in plan.facts if i == p.index]
            + ([plan.missing] if row["kind"] == "pending" else []),
        )
        matches = []
        for node, rx in zip(nodes, cues, strict=True):
            for m in re.finditer(r"(?<![a-z])(?:" + rx + r")(?![a-z])", s):
                matches.append(dict(start=m.start(), end=m.end(), target=node["target"]))
        row["mentions"] = sorted(matches, key=lambda z: z["start"])
        for m in row["mentions"]:
            obj = m["target"]
            # 'A pocket ... and a recess' cannot become one cut. A later
            # named dimension or a reference to 'the pocket' does not add a cut.
            if seen[obj] and f == "plate" and obj == nodes[1]["target"]:
                prefix = s[: m["start"]]
                if re.search(
                    r"\b(?:and|plus|then|also)\s+(?:(?:cut|mill|add|form|place|machine)\s+)?(?:a |one )(?:blind |circular |round |central |centred |centered |single |top )*$",
                    prefix,
                ) and not re.search(r"\s+(?:diameter|depth|radius|width)\b", s[m["end"] :]):
                    raise Issue("second cut", p.index, p.quote)
            if p.index not in seen[obj]:
                seen[obj].append(p.index)
        for k, b, i in plan.facts:
            if i != p.index:
                continue
            if (t := TERM.fullmatch(b)) and t[1] == k:
                raise Issue("self reference", p.index, p.quote)
            if (
                f == "plate"
                and k in ("thickness", "length", "width")
                and not TERM.fullmatch(b)
                and has("pocket|recess", s)
                and not has("x|y|z|plate|stock|blank|slab", s)
            ):
                raise Issue("cut does not own stock", p.index, p.quote)
    for n in nodes:
        n["mentions"] = seen[n["target"]]
        n["origin"] = "named" if n["mentions"] else "dimension" if n["arguments"] else "schema"
    return receipt


AXIS = {"length": "x", "width": "y", "thickness": "z"}

SHARED = {
    "gears": {"module", "face", "shaft", "bore", "backlash"},
    "spindle": {"seat", "gap"},
    "transmission": {"module", "face", "shaft", "key", "gap", "backlash"},
}


def conventions(f, p, keys):
    s = re.sub(r"[\s-]+", " ", p.quote.lower())
    if re.search(r"(?<!\w)[−-]\s*\d|[<>≤≥±≈~]", p.quote) or has(
        r"(?:(?<!from )above|under|below|over|at least|at most|up to|around|minimum|maximum|at best|greater than|less than|exceeding|no more than) (?=\d)|or (?:more|less|higher|lower|above|below)|(?:minimum|maximum|nominal range|not less|no fewer)",
        s,
    ):
        raise Issue("inequality or range", p.index, p.quote)
    if f == "plate":
        for k, axis in AXIS.items():
            others = "xyz".replace(axis, "")
            word = {
                "length": "length|long",
                "width": "width|wide|breadth",
                "thickness": "thickness|thick|gauge",
            }[k]
            if has(
                r"(?:"
                + word
                + r") (?:(?:is |runs )?(?:in|on|along|across|parallel to) )?(?:the )?["
                + others
                + r"]|["
                + others
                + r"] (?:axis |direction )?(?:plate )?(?:"
                + word
                + r")",
                s,
            ):
                raise Issue("wrong stock axis", p.index, p.quote)
            if set(keys) & AXIS.keys() == {k} and has("[" + others + "]", s) and not has(axis, s):
                raise Issue("wrong stock axis", p.index, p.quote)
    if SHARED.get(f, set()) & set(keys):
        if has(
            "only|just the (?:input|output|left|right|driven|driver)|one (?:of the )?(?:bearing|gear|wheel|journal|shaft|bore|keyway|key) alone|except|excluding|separately",
            s,
        ):
            raise Issue("restricted shared assignment", p.index, p.quote)
        if has(
            r"(?:shaft|axle|bearing|journal|key|seat) bore|bore (?:through|of|in) (?:the )?(?:shaft|axle|bearing|journal|key|seat)|(?:input|output|driver|driven) (?:gear |wheel )?(?:bore|shaft|face width|module)",
            s,
        ) and not has("both|common|shared|each", s):
            raise Issue("wrong shared owner", p.index, p.quote)
    if has(
        r"shaft bore|bore of (?:the )?shaft|bearing bore|internal shaft|shaft inner diameter|bore of (?:the )?bearing|teeth? (?:width|length)|keyway clearance only|bore clearance only",
        s,
    ):
        raise Issue("wrong owner", p.index, p.quote)
    if (
        has("and (?:a |one )(?:blind |circular |round )*(?:recess|pocket)", s)
        and len(re.findall(r"\b(?:recess|pocket|circular)\b", s)) >= 3
    ):
        raise Issue("possible second cut", p.index, p.quote)
