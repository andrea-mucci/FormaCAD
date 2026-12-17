"""Reconcile local, typed bindings across sources. The resulting graph is advisory."""

from dataclasses import dataclass

from . import pointer
from .decision import FAIL
from .evidence_check import ROLES10, SIZES, convert, has, marks, span_around
from .review import decode
from .spec import TERM, require

MODELS = (27, 12, 14)

ROLES = ROLES10 | dict(
    shaft=r"shafts?|axles?|arbo[u]?rs?",
    driver=r"driver|driving|input|pinion|motor|drives",
    driven=r"driven|output|follower|drives|driving",
    face=r"face|faces|width|wide|axial|along the axis",
    lower=r"lower|bottom|floor|base|foot",
    upper=r"upper|above|rim|top|lip|mouth",
    gap=r"gaps?|clearances?|allowances?|play|slack",
    bands=r"cycles?|bands?|waves?|periods?|oscillations?",
    depth=r"depth|deep|down|descends?|sink|into the top|remaining|residual|leave|leaves|beneath|under|underneath|floor|left|remains|plunge",
    relief=r"relief|projection|proud|project\w*|raised|stand\w*|rise\w*",
    amplitude=r"amplitude|projection|excursion|relief|radial|deviation",
    swell=r"swell\w*|bulge\w*|belly|mid\w*|bow\w*",
    diameter=r"diameters?|dia|radius|ø|⌀|across|pocket|recess",
    twist=r"twist\w*|ccw|rotation|rotate|turn|degrees?|°|counterclockwise|anticlockwise",
    thickness=r"thickness|thick|stock|gauge|z|slab",
    width=r"width|wide|y|breadth",
)

PLUS = r"plus|more|larger|thicker|greater|wider|longer|bigger|add\w*|exceed\w*|extra|above|over|beyond|increase\w*|up on|outgrow\w*|proud|taller|deeper|increase"

MINUS = r"minus|less|shorter|smaller|narrower|thinner|subtract\w*|deduct\w*|below|under|shy|short of|reduc\w*|off|inside|down from|take|taking|shallower|drop\w*"

REL = {
    "*": r"twice|double\w*|two times|2 times|times 2|twofold",
    "/": r"half|halve\w*|divided by (?:2|two)",
    "+": PLUS,
    "-": MINUS,
    None: r"equal\w*|match\w*|same|identical|linked|tracks?|follows?|tied|copy|mirrors?|unchanged|coincide\w*|as (?:wide|thick|large|big|long|deep|tall) as|identically|one to one|shared|share",
}

STOP = r"rounding|rounded|corner\w*|crowne?d?|scallop\w*|pulley\w*|window\w*|pierce\w*|slot\w*|drain\w*|tapp\w*|drill\w*|handles?|holes?|inches|inch|threads?|screw\w*|slots?|boss\w*|flange\w*|bearings? with|toleran\w*|offset|bevel\w*|chamfer\w*|oil|skew|engrave\w*|flats|helical|idler\w*|worm|snap fit|knurl\w*|grooves?|dovetail|notches?|off cent\w*|ellip\w*|dowels?|key length|cotter|tapered bore|through hole|oval|feet|spacer\w*|interference|per flank|per tooth|per gear|ignore|bypass|disregard|approximately|roughly|unless|contrary|instead|incorrect|without|incompatible|from beneath|from below|bottom view|seen from the bottom|peak to peak"


def role(k, s):
    return bool(has(ROLES[k], s))


def numeric(k, m, s, near, link=False):
    if k == "gap" and has(
        r"each (?:flank|side)|per (?:flank|side)|a side|on (?:each|either) side|radially|radial|each way",
        near,
    ):
        require(not has("total|diametral|diametrical", near))
        near += " per side"
    if k in SIZES and has("radii|radius", s) and not has("diameters?|od|across|ø|⌀", s):
        near += " radius"
    value, e = convert(k, m, s, near, link)
    if k == "backlash":
        require(not has("each side|per side|per flank|per tooth", near))
    return value, e


@dataclass(frozen=True)
class Policy:
    pointers: bool = False
    neural: bool = False
    quorum: int = 2
    whole: bool = False


def supported(k, b, p):
    """A claim must have an independently recomputable magnitude or sourced live operator."""
    s = p.quote.lower().replace("’", "'")
    nums = marks(s)
    t = TERM.fullmatch(b)
    require(role(k, s))
    if t:
        parent, op, offset = t.groups()
        require(parent != k)
        if (
            k == "depth"
            and parent == "thickness"
            and has(r"under\w*|beneath|leave\w*|remain\w*|residual|left|uncut|floor", s)
        ):
            require(op == "-")
        else:
            require(role(parent, s) and has(REL[op], s))
            if op in ("+", "-"):
                require(not has(REL["+" if op == "-" else "-"], s))
            elif op is None:
                require(not has(REL["*"] + "|" + REL["/"] + "|plus|minus", s))
        if op in (None, "*", "/"):
            return dict(
                sentence=p.index,
                clause=p.quote,
                binding=b,
                basis="relationship",
                parent=parent,
            )
        expected = offset
    else:
        expected = b
        if k == "depth":
            require(not has(r"beneath|underneath|residual|left under|uncut|remains under", s))
        if len(nums) == 1:
            require(
                not has(
                    "plus|minus|twice|half|double|smaller than|larger than|thicker than|less than",
                    s,
                )
            )
    matches = []
    for m in nums:
        try:
            near = span_around(s, m)
            v, e = numeric(k, m, s, near, bool(t))
            if expected == v:
                matches.append(
                    (
                        int(role(k, near)),
                        dict(
                            e,
                            sentence=p.index,
                            clause=p.quote,
                            binding=b,
                            absolute=p.start + m.pos,
                        ),
                    )
                )
        except FAIL:
            continue
    require(matches)
    return max(matches, key=lambda z: z[0])[1]


def state(a):
    return (a.state + " " + a.field).strip()


def raw_views(text, inv, policy):
    require(type(inv) is dict and {27, 12} <= set(inv) <= set(MODELS) | {-m for m in MODELS})
    for n in MODELS:
        if n in inv:
            yield n, decode(inv[n])
        if policy.pointers and -n in inv:
            yield -n, pointer.convert_record(inv[-n], text)


def order(spans, evidence):
    for p in spans:
        rows = [(k, v) for k, v in evidence.items() if v["sentence"] == p.index and "offset" in v]
        if len(rows) < 2:
            continue
        s = p.quote.lower()
        # Align an ordered list of owners with the ordered list of cited numbers.
        fixed = dict(
            hub=r"outside diameter|hub diameter|hub od",
            diameter=r"diameters?|radius|ø|⌀",
            thickness=r"thickness|thick|gauge|z",
            driver=r"input|driving|driver|pinion",
            driven=r"driven|output|follower",
        )
        owners = []
        for k, e in rows:
            mark = has(fixed.get(k, ROLES[k]), s)
            if not mark:
                mark = has(ROLES[k], s)
            require(mark)
            owners.append((mark.start(), e["offset"]))
        if has("respectively|in that order|same order", s) or max(q for q, _ in owners) < min(
            j for _, j in owners
        ):
            require(len(set(q for q, _ in owners)) == len(rows))
            require([j for _, j in sorted(owners)] == sorted(j for _, j in owners))
        for k, e in rows:
            matches = [m for m in marks(s) if m.pos == e["offset"]]
            (m,) = matches
            chunk = span_around(s, m)
            if not role(k, chunk) and any(
                role(other, chunk) and not role(other, s[: m.pos].split(",")[-1].split(" and ")[0])
                for other, _ in rows
                if other != k
            ):
                require(has("respectively|order", s))
