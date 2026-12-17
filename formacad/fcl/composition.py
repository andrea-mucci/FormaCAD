"""Reconstruct typed clauses without model text or reference answers."""

import re
from dataclasses import replace
from fractions import Fraction

from . import ownership, refined
from .decision import FAIL
from .facts import (
    NAMES,
    RADIUS,
    REL,
    SIDE,
    Ledger,
    clauses,
    convert_one,
    extract,
    has,
    link,
    marks,
    role,
    scope,
)
from .ground import Reading, segment
from .review import partial
from .spec import FIELDS, Design, envelope, expr, require

MORE = frozenset(
    """
i'm i'd i'll let's it's that's i'll we're we've hasn't haven't we're you've
after up like out lay draw sketch construct need needs drawing model think want want it asks asking
decided undecided torn choosing yet made settled still picked finalizing weighing go please
at use takes call calls comes called must kept leave kept remain remaining holds holds
holds hold run runs per continue coming reaches rises run run begin start start finish ends
plan specify parameter decide undecided throughout build measuring take measures exactly
mean smooth nominal before exterior bare decorate decorated decorative interweave interlace
driven driver driving gear wheel input output mate pinion faces outside keys standard common
fit fitting fits placed sits defined define resize resize changes changed whenever changes
larger bigger greater wider narrower shorter taller higher more less wider twice half double
thicker thinner match matches tracks subtract subtracting derives derive tied equals add
is equal follows always link linked controls amounts higher changing give choose allow
such this these them its it each either or position midway outward axial view total
than measure cut mill uncut metal stock shallow full dimension sized leave left material
longer taking switch alternative undecided want running gear hub spindle bottom floor inside taper count
""".split()
)

DISCOURSE = r"(?:please |i need |i want |i'd like |i'll take |let's |can you |we need |go with |i'm after |i'll use |i'd prefer )"

SIZES = r"\d+(?:\.\d+)?\s*(?:cm|mm|centimetres?|millimetres?|centimeters?|millimeters?)"

UNCERTAIN = r"or|choos(?:e|ing) between|choice|deciding between|open between"

RESIDUAL = r"floor|residual|remaining|underneath|beneath|material left|stock left|uncut"


def safe(f, text, key=""):
    ownership.check(f, text, key)
    require(all(c.isascii() or c in "’°Øø⌀" for c in text))
    require(not re.search(r"(?<![a-zA-Z])(?:MM|Mm|mM|Cm|cM|CM)(?![a-zA-Z])", text))
    s = re.sub(r"[\s,:-]+", " ", text.lower().replace("’", "'"))
    require(
        not has(
            r"at least|at most|unless|each flank|inclined|inclination|fillets?|per turn|additional|extra|on top of|after fluting|minus sign|different|ignore|replace|radial backlash|over the (?:flutes|ribs)|left hand|right hand|unkeyed|clear opening|except",
            s,
        )
    )
    require(not re.search(r"[-+]\s*\d|\d\s*[-+]\s*\d", text))
    if f == "plate":
        require(
            not has(
                "underside|base|edge|edges|lower|bottom|back|sides?|square|triangular|holes?|slots?|pockets|recesses|tapered|through",
                s,
            )
        )
    if f in ("ornament", "vase"):
        require(
            not has(
                "inside|internal|inner|reverse|clockwise|cw|vertical wall|total relief|peak|crest|per rib|per flute|per cycle",
                s,
            )
        )
    if f in ("transmission", "spindle"):
        require(
            not has(
                r"clearance along|clearance at the end|bore radius|keyway depth|shaft length|bearing length|key width and|round key|hub height",
                s,
            )
        )


def clean(f, s):
    s = s.lower().replace("’", "'")
    s = (
        re.sub(
            r"\b(?:i haven't picked one yet|no decision yet|not yet decided|i haven't decided yet)\b",
            "undecided",
            s,
        )
        if has("or|choose between", s)
        else s
    )
    s = re.sub(
        r"\b(?:i'm weighing up|we're choosing between|i'm choosing between)\b",
        "choose between",
        s,
    )
    s = re.sub(
        r"\b(?:through|over) (?=\d+(?:\.\d+)? (?:axial cycles?|degrees?|deg|°))",
        "by ",
        s,
    )
    s = re.sub(r"\b((?:radial |axial )?width) of (?:the )?hub\b", "hub axial width", s)
    s = re.sub(r"\baxial hub width\b", "hub axial width", s)
    s = re.sub(r"\b(?:side|size) of (?:the |each )?square keys?\b", "square key size", s)
    s = re.sub(
        r"\b(?:radial )?wall (?:thickness )?at the (?:lip|rim|top)\b",
        "upper radial wall",
        s,
    )
    s = re.sub(r"\b(?:rim|top) wall\b", "upper wall", s)
    s = re.sub(r"\b(bearing (?:seats|journals))\b", "journal", s)
    s = re.sub(r"\b(less|smaller|bigger|larger) in diameter than\b", r"\1 than", s)
    s = (
        re.sub(r"\b(less|more) than its outside diameter\b", r"\1 than hub diameter", s)
        if "hub" in s
        else s
    )
    s = re.sub(r"\bshort of\b", "less than", s)
    s = re.sub(r"\bfaces\b", "face", s)
    s = re.sub(
        r"\b(?:outward |mean |common |shared )(?=face width|foot|waist|shoulder|mouth|shaft diameter|gear module|radial relief)",
        "",
        s,
    )
    s = re.sub(r"\b(?:whatever (?:the )?(?:stock )?thickness|if (?:the )?\w+ changes), ", "", s)
    s = re.sub(r"\b(?:below|under) (?:that |the )?(pocket|recess)\b", r"underneath the \1", s)
    s = re.sub(r"\b(?:uncut|metal) underneath", "material underneath", s)
    s = re.sub(r"^cut (?=\d+ flutes?\b)", "make ", s)
    s = re.sub(r"\b(?:undecided|torn|choosing|deciding) between\b", "choose between", s)
    s = re.sub(r"\b(?:i'm after|i'm looking for)\b", "i want", s)
    s = re.sub(
        r"\b(?:from (?:the )?foot|from (?:the )?bottom) up to (?:the )?(?:rim|top)\b",
        "from bottom to top",
        s,
    )
    s = re.sub(r"\b(?:radial )?wall at the (?:cavity )?floor\b", "lower radial wall", s)
    s = re.sub(
        r"\bat the bottom of the cavity (?:keep|allow) (?:the )?radial wall\b",
        "lower radial wall",
        s,
    )
    s = re.sub(
        r"\bat the (?:rim|top) allow (" + SIZES + r") radial thickness",
        r"upper wall \1",
        s,
    )
    s = re.sub(r"\bat the cavity floor$", "at the base", s) if "radial wall" in s else s
    s = re.sub(r"\btaper to (" + SIZES + r") at the rim$", r"upper radial wall \1", s)
    s = re.sub(r"^two-shaft ", "two shafts ", s)
    s = re.sub(
        r"\b(?:on the smooth (?:outer|outside) (?:contour|profile)(?: before relief)?,? )",
        "",
        s,
    )
    s = s.replace("two journal", "two bearing journal")
    s = re.sub(r"\bmatch\b", "matches", s)
    s = re.sub(r"\b(?:viewed|seen|looking) from above the ", "viewed from above, the ", s)
    s = re.sub(r"\bthrough a total of (?=\d)", "by ", s)
    s = s.replace("no decision yet", "undecided") if "choose between" in s else s
    s = s.replace("radial thickness at the rim", "upper wall")
    s = re.sub(
        r"^taper to (" + SIZES + r") (?:radial thickness at the rim|upper wall)$",
        r"upper radial wall \1",
        s,
    )
    s = re.sub(
        r"\b(?:centered top |centred top )pocket diameter",
        "centered pocket diameter",
        s,
    )
    return (
        refined.rewrite(f, s)
        .replace("square key set", "square key size")
        .replace("square key size set", "square key size")
    )


def relation(f, s, ms):
    s = re.sub(r"^" + DISCOURSE, "", s).strip()
    s = re.sub(
        r"^(?:for )?(?:the )?(.+?) (?:always )?(add|subtract) (" + SIZES + r") (?:to|from) (.+)$",
        lambda m: m[1] + " follows " + m[4] + (" plus " if m[2] == "add" else " minus ") + m[3],
        s,
    )
    s = re.sub(
        r"\b(?:stay|remains?|equal to|trail|follows?|linked to|set to|held at|at|should be|is to be)\b",
        " follows ",
        s,
    )
    s = re.sub(
        r"^(?:for|use|cut|size|compute|derive|keep|always|set|give|hold|allow|specify|base) ",
        "",
        s,
    )
    s = re.sub(r"\b(?:twice as (?:wide|thick|high|long) as|double the size of)\b", "twice", s)
    s = re.sub(
        r"\b(?:lower|upper) (?:radial )?wall thickness\b",
        lambda m: m[0].split()[0] + " wall",
        s,
    )
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(
        r"^(?:(?:the|turn|both|keep|cut|always|use|add|give|their|its|make|set) )+",
        "",
        s,
    )
    s = re.sub(r"^two bearing journal", "journal", s)
    s = s.replace("journal to a diameter", "journal diameter")
    s = re.sub(
        r"^(?:a |the )?(?:centred|centered|central) (?:round |circular |blind )*pocket (?:of |with )?diameter ",
        "pocket diameter ",
        s,
    )
    s = s.replace("centered top pocket diameter", "pocket diameter").replace(
        "centered pocket diameter", "pocket diameter"
    )
    s = s.replace(" by taking ", " ").replace("twice that ", "twice ")
    s = re.sub(r" as (?:it|that|the size) changes$", "", s)
    return link(f, s, ms)


def atomic(f, s):
    if f == "plate":
        if has("pocket|recess", s):
            require(not has("width|length|wide|long|height|thickness|thick|[xy]", s))
        require(
            not has("stock|plate|blank", s)
            or not has("radius|depth|diameter|deep", s)
            or has("pocket|recess", s)
        )
    if f in ("gears", "transmission", "spindle"):
        if has("backlash", s):
            require(not has("side|per|gear width|key|teeth|radius|diameter|module|bore|shaft", s))
        if has("gap|clearance|allowance", s):
            require(
                not has(
                    "shaft diameter|bore diameter|outside diameter|length|width of the key|backlash|face|module|seats|bearing|teeth|axial",
                    s,
                )
            )
        if has("key|keys", s):
            require(
                not has(
                    "diameter|radius|bore|height|depth|axial|length|clearance|gap|tooth|teeth|module",
                    s,
                )
            )
    if (
        f in ("spindle", "transmission")
        and has("per side|each side", s)
        and has("bores?|keyways?", s)
    ):
        s += " clearance"
    return role(f, s)


def compile_ledger(f, text):
    safe(f, text)
    spans = tuple(segment(text))
    parts = [clean(f, p.quote) for p in spans]
    scope(f, "; ".join(parts), additional=MORE)
    evidence = {}
    choice = None
    for p, s in zip(spans, parts, strict=True):
        original = p.quote.lower().replace("’", "'")
        require(re.findall(r"\d+(?:\.\d+)?", original) == re.findall(r"\d+(?:\.\d+)?", s))
        if has("respectively", s):
            facts = refined.ordered(f, p)
            require(not (set(facts) & set(evidence)))
            evidence.update(facts)
            continue
        transformed = replace(p, quote=s)
        old_marks = [
            m
            for m in marks(original.replace("two-shaft", "two shafts"))
            if not (m.raw == "one" and re.search(r"(?:lower |upper |picked )$", original[: m.pos]))
        ]
        seen = 0
        # Clause-local referent is unambiguous only for the other gear in this two-wheel family.
        if (
            f in ("gears", "transmission")
            and "its mate" in s
            and ("driver" in evidence) != ("driven" in evidence)
        ):
            s = s.replace("its mate", "output" if "driver" in evidence else "input")
            transformed = replace(p, quote=s)
        for raw, start in clauses(s.replace("-", " ")):
            q = raw.strip()
            ms = marks(q)
            if has(UNCERTAIN, q):
                require(
                    choice is None
                    and len(ms) == 2
                    and not has(RESIDUAL if f == "plate" else "per flank", q)
                )
                require(has("or|between", q) and has("or|and", q[ms[0].end : ms[1].pos]))
                k = atomic(f, q)
                require(not has(SIDE + "|" + RADIUS, q))
                values = [convert_one(k, m, q, start, transformed)[0] for m in ms]
                opts = tuple(map(Fraction, values))
                require(len(set(opts)) == 2)
                choice = (k, opts)
                seen += 2
                continue
            linked = (
                has(REL, q)
                or (f == "plate" and has(RESIDUAL, q))
                or has(r"(?:add|subtract) " + SIZES + r" (?:to|from)", q)
            )
            if not ms and not linked:
                require(
                    has(
                        NAMES[f]
                        + "|pocket|recess|fluting|flutes|taper|profile|gear|keyed|bearings?|clips|keyway|vessel|ribs|spindle|transmission|outside diameters|shafts?|undecided|unspecified",
                        q,
                    )
                )
                continue
            if linked and not (
                len(ms) == 1
                and has("equals?", q)
                and not has(r"half|double|twice|more|less|than|plus|minus", q)
            ):
                k, driver, op = relation(f, q, ms)
                require(k != driver and driver in FIELDS[f])
                v = driver + op
                e = dict(depends=driver, basis="link", sentence=p.index, turn=1)
                if ms:
                    require(len(ms) == 1 and op in ("+", "-"))
                    val, e = convert_one(k, ms[0], q, start, transformed, True)
                    v += val
                    e.update(depends=driver, basis="link")
            else:
                require(len(ms) == 1)
                k = atomic(f, q)
                v, e = convert_one(k, ms[0], q, start, transformed)
            if ms:
                m = old_marks[seen]
                require(m.raw == e["literal"] and m.unit == ms[0].unit)
                e.update(offset=m.pos, absolute=p.start + m.pos)
                seen += 1
            require(k in FIELDS[f] and k not in evidence)
            evidence[k] = dict(e, binding=expr(k, v), clause=p.quote)
        require(seen == len(old_marks))
    missing = [k for k in FIELDS[f] if k not in evidence]
    require(len(missing) <= 1 and (not choice or missing == [choice[0]]))
    facts = tuple(
        (k, evidence[k]["binding"], evidence[k]["sentence"]) for k in FIELDS[f] if k in evidence
    )
    plan = Reading(f, spans, facts, missing[0] if missing else "", choice[1] if choice else ())
    return Ledger(plan, evidence)


def interpret(text):
    """Parser agreement is binding. Never prefer the proposal when readings diverge."""
    options = []
    segment(text)
    for f in FIELDS:
        if not has(NAMES[f], text):
            continue
        try:
            safe(f, text)
        except FAIL:
            continue
        for reader in (
            (compile_ledger, refined.rebuild)
            if has("respectively", text)
            else (compile_ledger, extract, refined.rebuild)
        ):
            try:
                ledger = reader(f, text)
                if ledger.plan.missing:
                    partial(ledger.plan)
                else:
                    envelope(Design.parse(ledger.plan.output()))
                options.append(ledger)
            except FAIL:
                pass
    require(options and all(a.plan == options[0].plan for a in options))
    return options[0]
