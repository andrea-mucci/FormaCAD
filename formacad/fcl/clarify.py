"""One-field clarification, consumed under the host's one-use revision key.

The reply must be a complete measurement phrase for the pending field or an
explicit option token from its question. No stripping unknown modifiers or
calling a language model to regenerate existing bindings."""

import re
from fractions import Fraction

from . import composition, guarded
from .decision import show
from .evidence_check import SIZES, UNITS_RE, decimal, marks
from .fusion import numeric
from .ground import Reading, segment
from .mentions import conventions
from .obligations import OWNERS, ownership
from .spec import FIELDS, UNITS, expr, require
from .surface import inspect

LABELS = {
    "length": "stock length along X",
    "width": "stock width along Y",
    "thickness": "stock thickness along Z",
    "diameter": "centred pocket diameter",
    "depth": "blind pocket depth down from the top face",
    "driver": "input gear tooth count",
    "driven": "output gear tooth count",
    "module": "common gear module",
    "face": "common gear face width",
    "bore": "common gear bore diameter",
    "shaft": "shaft outside diameter",
    "seat": "diameter for both bearing journals",
    "hub": "hub outside diameter",
    "key": "square key side length",
    "gap": "total clearance across the bore diameter and across the keyway width",
    "backlash": "total circular backlash between gears",
    "floor": "floor thickness",
    "wall": "radial wall thickness",
    "lower": "radial wall thickness at the cavity floor",
    "upper": "radial wall thickness at the rim",
    "swell": "additional radial bulge at mid-height",
    "height": "overall body height",
    "relief": "outward rib relief",
    "amplitude": "radial flute amplitude from the mean",
    "ribs": "rib count",
    "bands": "axial cycle count",
    "flutes": "flute count",
    "twist": "total counterclockwise twist from foot to rim seen from above",
}


def label(family, key):
    if key in {"mouth", "foot", "waist", "shoulder"}:
        return key + (" mean" if family == "vase" else "") + " outside diameter before relief"
    if key == "face" and family == "spindle":
        return "axial hub width"
    if key == "shaft" and family != "spindle":
        return "common shaft outside diameter"
    if key == "key" and family == "transmission":
        return "side length for both square keys"
    return LABELS[key]


def menu(plan):
    require(not plan.options or len(plan.options) == 2 and len(set(plan.options)) == 2)
    return dict(zip(("A", "B"), map(decimal, plan.options)))


def question(plan, base):
    f, k = plan.family, plan.missing
    scope = label(f, k)
    unit = {"count": "", "mm": " mm", "deg": " degrees"}[UNITS[k]]
    choices = menu(plan)
    if choices:
        values = " or ".join(f"{n}{unit}" for n in choices.values())
        ask = f"Which {scope} should I use, {values}? Reply with the value or say “option A” for {choices['A']}{unit} or “option B” for {choices['B']}{unit}."
    else:
        ask = f"What {scope} should I use" + (f" in{unit}" if unit else "") + "?"
    if k == "gap":
        ask += " Label any per-side value explicitly."
    if base["affected"]:
        ask += " This also sets " + ", ".join(label(f, dep) for dep in base["affected"]) + "."
    return dict(base, question=ask, owner=OWNERS[f][k], options=list(choices.values()))


ROLES = {
    "length": r"(?:(?:stock|plate|blank) )?(?:x )?length(?: in x)?",
    "width": r"(?:(?:stock|plate|blank) )?(?:y )?width(?: in y)?",
    "thickness": r"(?:(?:stock|plate|blank) )?(?:z )?(?:thickness|gauge)",
    "depth": r"(?:(?:blind )?(?:pocket|recess|cut) )?depth(?: from the top(?: face)?)?",
    "module": r"(?:common )?(?:gear )?module",
    "driver": r"(?:input|driver|driving|pinion)(?: gear| wheel)?(?: tooth count| teeth)?",
    "driven": r"(?:output|driven|follower)(?: gear| wheel)?(?: tooth count| teeth)?",
    "face": r"(?:common )?(?:gear )?(?:axial )?face width",
    "key": r"(?:square )?keys?(?: side(?: length)?| size)?",
    "backlash": r"(?:total )?(?:(?:circular|tangential|circumferential) )?backlash|total",
    "wall": r"(?:radial )?wall(?: thickness)?",
    "lower": r"lower (?:radial )?wall(?: thickness)?|(?:radial )?wall(?: thickness)? at the (?:cavity )?floor",
    "upper": r"upper (?:radial )?wall(?: thickness)?|(?:radial )?wall(?: thickness)? at the (?:rim|lip|mouth)",
    "floor": r"(?:base|floor|bottom) thickness|floor",
    "height": r"(?:overall )?(?:body )?height",
    "relief": r"(?:(?:outward|radial) )?(?:rib )?(?:relief|projection)",
    "amplitude": r"(?:radial )?(?:flute )?(?:amplitude|excursion)",
    "swell": r"(?:radial )?(?:bulge|swell)",
    "ribs": r"rib count|ribs",
    "bands": r"(?:axial )?(?:(?:cycle|band) count|bands|cycles)",
    "flutes": r"flute count|flutes",
    "twist": r"(?:total )?(?:(?:ccw|anticlockwise|counterclockwise) )?(?:rotation|twist)|ccw|anticlockwise|counterclockwise",
}

ROUND = {
    "diameter": r"(?:circular )?(?:pocket|recess|cut)",
    "bore": r"(?:gear )?bores?",
    "seat": r"(?:bearing )?(?:seats?|journals?)",
    "shaft": r"shafts?|axles?",
    "hub": "hub",
    "foot": "foot",
    "mouth": "mouth|rim|lip",
    "waist": "waist",
    "shoulder": "shoulder",
}

STOCK = {"length": "long", "width": "wide", "thickness": "thick"}

PROMPT = re.compile(
    r"^(?:please )?(?:(?:use|pick|choose|select|set|allow|go with|give|take|make|"
    r"let's use|let's go with|i choose|i want|i'll take|i'll go with) )?"
)

FIT = r"(?:(?:the |both )?bores? and (?:the )?keyways?)"

BASIS = r"(?:on each side|each side|per side|radial|total|diametral|diametrical)"

GAP = r"(?:clearances?|allowance|gap|play)"


def phrase(f, k, core):
    if core in ("@", "it @", "it to @"):
        return True
    if k == "gap":
        return re.fullmatch(
            rf"(?:(?:the |a )?(?:{BASIS} )?(?:{FIT} )?{GAP}(?: to| of| is)? )?"
            rf"@(?: {GAP})?(?: {BASIS})?(?: {GAP})?(?: (?:in|for) {FIT}(?: {GAP})?)?",
            core,
        )
    if k in SIZES:
        host = ROUND[k]
        size = r"(?:diameters?|dia|radius|radii)"
        if k not in ("diameter", "bore"):
            size = rf"(?:(?:outside|outer) {size}|od|{size})"
        if k in ("foot", "waist", "mouth", "shoulder"):
            core = core.removesuffix(" before relief").removeprefix("mean ")
            host = rf"(?:(?:outside|outer) )?(?:{host})"
        if k == "bore":
            core = core.removeprefix("both gears a ")
        if k in ("shaft", "bore", "seat") and not (k == "shaft" and f == "spindle"):
            if re.fullmatch(rf"@ for (?:both|each) (?:{host})", core):
                return True
            host = rf"(?:(?:both|each|common|shared) )?(?:{host})"
        if re.fullmatch(rf"(?:(?:the )?(?:{host}) )?@ in {size}", core):
            return True
        role = rf"(?:(?:{host}) )?{size}|{size} of (?:the )?(?:{host})"
    elif k == "face" and f == "spindle":
        role = "hub axial width|axial hub width|hub width|axial width"
        if core in ("the hub @ wide", "hub @ wide"):
            return True
    else:
        role = ROLES[k]
    if k in STOCK and re.fullmatch(rf"(?:(?:the )?(?:plate|stock|blank) )?@ {STOCK[k]}", core):
        return True
    if k == "twist":
        core = re.sub(r" (?:as )?(?:seen )?from above$", "", core)
    if k == "depth" and re.fullmatch(r"@ deep(?: from the top(?: face)?)?", core):
        return True
    return re.fullmatch(
        rf"(?:(?:the|a|an) )?(?:{role})(?: to| is| of| at)? @|"
        rf"@ (?:(?:on|for|as) (?:the )?)?(?:{role})",
        core,
    )


def measurement(f, k, s):
    (m,) = marks(s)
    require(m.raw[0].isdigit() and re.findall(r"\d+(?:\.\d+)?", s) == [m.raw])
    unit = UNITS_RE.match(s[m.end :])
    end = m.end + (unit.end() if unit else 0)
    require(UNITS[k] == "count" or m.unit)
    require(re.fullmatch(r"[a-z0-9 ,.'° \t]+", s))
    require((not m.pos or s[m.pos - 1].isspace()) and (end == len(s) or s[end] in " ,\t"))
    core = " ".join((s[: m.pos] + "@" + s[end:]).split())
    core = PROMPT.sub("", core).removesuffix(" please").removesuffix(",")
    require(phrase(f, k, core))
    value, evidence = numeric(k, m, s, s)
    return expr(k, value), evidence


def answer(reader, plan, reply):
    require(type(reply) is str and len(reply) <= 512)
    f, k = plan.family, plan.missing
    (p,) = segment(reply, 2, len(plan.spans) + 1)
    composition.safe(f, reply, k)
    guarded.check(f, reply, k)
    inspect(reply, f, k)
    conventions(f, p, [k])
    s = p.quote.lower().replace("’", "'")
    token = re.fullmatch(r"(?:(?:use|choose|pick|i choose) )?option ([ab])(?: please)?", s)
    if token:
        choices = menu(plan)
        key = token[1].upper()
        require(key in choices)
        value = choices[key]
        evidence = dict(basis="displayed option", choice=key, menu=choices, unit=UNITS[k])
    else:
        value, evidence = measurement(f, k, s)
    require(not plan.options or Fraction(value) in plan.options)
    ownership(f, k, value, p)
    facts = {a: (a, b, i) for a, b, i in plan.facts}
    require(k not in facts and set(facts) == set(reader.frozen))
    facts[k] = (k, value, p.index)
    result = Reading(f, plan.spans + (p,), tuple(facts[a] for a in FIELDS[f]))
    require(result.factmap() == plan.factmap() | {k: value})
    row = dict(evidence, sentence=p.index, clause=p.quote, binding=value)
    if "offset" in row:
        row["absolute"] = p.start + row["offset"]
    return show(result, reader.frozen | {k: row}, "one confirmed measurement")
