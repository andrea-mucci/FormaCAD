"""Gen67 synthetic requests. The first 120k examples are the intact Gen66 release.

The next 60k mix labels, instructions, paired measurements and value-first
callouts. Each clause carries its own reading-order roles through reordering.
A contradiction requires clarification. A clear exclusion of an absent option
is compatible with an otherwise complete design.
"""

from random import Random

from formacad.data import design_diverse as previous
from formacad.data import design_requests as source
from formacad.data.design_requests import Example
from formacad.data.design_schema import Program

_FAMILIES = (*source.FAMILIES, "shaft")
TRAIN_SIZE = previous.TRAIN_SIZE + 15_000 * len(_FAMILIES)
_NEXT_RANK = {"plate": 35_000, "ring": 27_500, "planter": 27_500, "shaft": 30_000}
_ISSUES = ("missing", "conflict", "choice", "unit", "extra", "foreign", "negation")


def _program(family: str, rank: int, rng: Random) -> Program:
    """Continue the disjoint dimension pairs of Gen66 within its anchor split."""
    index = _NEXT_RANK[family] + rank
    if family == "shaft":
        ops = ("shaft", "bushings", "housing")
        if rank % 2:
            ops += ("spacer",)
        return previous.shaft_dimensions(ops, index, previous.SHAFT_ANCHORS, rng)

    variants = source.VARIANTS[family]
    ops = variants[index % len(variants)]
    anchors = source.TRAIN_ANCHORS[family]
    if family != "planter":
        return source.dimensions(ops, index, anchors, rng)

    # Gen66 exhausted the tenths and started interleaving half-step diameters.
    offset = index - 701 * len(anchors)
    base = source.dimensions(ops, offset, anchors, rng)
    row = ((offset * 7919 + 173) // len(anchors)) % 700
    return Program(ops, {**base.values, "diameter": (7005 + 10 * row) / 100})


_SUBJECTS = {
    "plate": (
        "a rectangular tooling plate", "a flat rectangular base", "a mounting plate",
        "a rectangular adapter plate", "a rectangular plate for a fixture",
    ),
    "ring": (
        "a ring fitted flush inside a cylindrical seat",
        "a ring plus a concentric sleeve of matching height",
        "an annular ring in a housing flush at both ends",
        "a ring inside a coaxial collar of the same height",
    ),
    "planter": (
        "a round straight sided planter", "a cylindrical pot for seedlings",
        "a cylindrical flower planter", "a round plant pot", "a cylindrical herb pot",
    ),
    "shaft": (
        "a centred shaft through a tubular housing with 2 opposed bushes flanged outwards",
        "a round housing and centered shaft with identical bushings flanged out at each end",
        "a centered shaft in a housing with a bush at either end and both flanges outside",
        "a centered shaft in a round housing with 2 matching bushes and outward facing flanges",
    ),
}

_FEATURES = {
    "drill": (
        "4 through holes, one at each corner", "a through bore at every corner",
        "a set of four corner mounting holes", "through holes in all 4 corners",
    ),
    "pocket": (
        "a circular blind recess on top at the centre", "a round pocket in the middle",
        "a centered flat bottom circular pocket", "a round relief cut at the center",
    ),
    "spiral": (
        "raised spiral ribs around the outside", "a pattern of helical ridges",
        "twisted external ribs", "spiral ribbing on the exterior",
    ),
    "drain": (
        "a ring of drain holes through the floor", "evenly spaced bottom drains",
        "a circular array of weep holes", "a drainage pattern through the base",
    ),
    "saucer": (
        "a saucer below it", "a drip dish underneath",
        "a matching water tray", "a round catch pan",
    ),
    "spacer": (
        "a matching center spacer sleeve between the bushes",
        "a matching sleeve spacer between the bush ends",
        "a matching distance tube filling the space between the bushes",
    ),
}

_OPTIONS = {
    "plate": ("drill", "pocket"),
    "ring": (),
    "planter": ("spiral", "drain", "saucer"),
    "shaft": ("spacer",),
}
_EXCLUSIONS = {
    "drill": "no corner holes", "pocket": "no central pocket",
    "spiral": "no spiral ribs", "drain": "no drain holes",
    "saucer": "no saucer", "spacer": "no spacer",
}

# Contradict a requested property, including core geometry on option-free parts.
_NEGATIONS = {
    "plate": ("do not make it rectangular", "no rectangular outline", "it must not be flat"),
    "ring": (
        "do not use equal heights", "not flush at the ends",
        "the ring must not be concentric with its seat",
    ),
    "planter": ("do not make it round", "no cylindrical body", "not circular in section"),
    "shaft": ("do not center the shaft", "no outward flanges", "the bushes must not match"),
}
_EXTRAS = (
    "an off axis hole", "a countersunk hole", "a side slot", "a chamfer on the rim",
    "a threaded bore", "a fillet around the outside", "a rectangular cutout",
    "a rounded lip", "an internal groove", "a bevel on one side", "a tapered section",
    "a circular boss", "a snap fit clip", "a pair of tabs", "a knurled surface",
    "an engraved label", "a milled flat", "a recess near the edge",
)

# Two drawing labels and a sentence fragment for each role. Choose independently
# within each request so adjacent numbers need not share a grammatical order.
_TOLERANCE = ("tolerance per fit diameter", "tol on each mating Ø", "hold each fit Ø to ±{}")
_TERMS = {
    "plate": {
        "length": ("length overall", "plate length", "stretch it to {} long"),
        "width": ("breadth", "plate width", "make it {} wide"),
        "thickness": ("sheet thickness", "stock gauge", "start with {} thick stock"),
        "bore": ("bolt hole diameter", "corner drill size", "use Ø{} for all corner holes"),
        "inset": ("edge to hole centre", "corner setback", "set centers {} from both edges"),
        "diameter": ("pocket dia", "central recess Ø", "cut the recess {} across"),
        "depth": ("pocket depth", "recess depth", "go {} deep in the middle"),
    },
    "ring": {
        "diameter": ("OD of ring", "ring external diameter", "ring measures {} across outside"),
        "bore": ("ring internal dia", "ID of ring", "open up the ring bore to {}"),
        "height": ("common axial length", "height of both", "both parts stand {} high"),
        "wall": ("seat wall thickness", "outer sleeve wall", "keep {} of wall on the housing"),
        "clearance": ("diametral clearance", "diameter clearance", "allow {} play on diameter"),
        "tolerance": _TOLERANCE,
    },
    "planter": {
        "diameter": ("planter OD", "external diameter", "allow {} across the outside"),
        "height": ("pot height", "overall height", "stand it {} tall"),
        "wall": ("shell thickness", "side wall gauge", "leave {} of material in the sides"),
        "floor": ("bottom gauge", "floor thickness", "keep the base {} thick"),
        "ribs": ("rib total", "number of ridges", "run {} ribs around the pot"),
        "twist": ("total spiral angle", "rib twist", "turn each rib through {}"),
        "drains": ("number of outlets", "drain hole count", "drill {} holes in the floor"),
        "bore": ("drain hole size", "outlet diameter", "bore each drain to {}"),
        "clearance": ("saucer gap per side", "radial play", "allow {} each side in the tray"),
    },
    "shaft": {
        "diameter": ("shaft dia", "rod OD", "turn the shaft to Ø{}"),
        "length": ("shaft overall length", "rod length", "cut the shaft {} long"),
        "wall": ("radial bush wall", "bushing wall gauge", "leave {} on each bush wall"),
        "height": ("bush barrel length", "bushing insertion depth", "each bush extends {} inside"),
        "flange": ("flange gauge", "bush flange thickness", "make each flange {} thick"),
        "clearance": (
            "diametral gap per fit", "diametral play both fits", "allow {} on diameter at both fits",
        ),
        "tolerance": _TOLERANCE,
        "span": ("housing overall length", "housing span", "cut the housing {} long"),
        "shell": ("housing wall gauge", "housing shell thickness", "leave {} on the housing wall"),
    },
}
_AXES = {
    "length": ("X", "X extent", "run {} along X"),
    "width": ("Y", "Y extent", "run {} along Y"),
    "thickness": ("Z", "Z extent", "run {} along Z"),
}


def _quantity(field, value, rng, wrong=False):
    if field in {"drains", "ribs"}:
        return str(int(value)) + (rng.choice((" cm", " mm", "°")) if wrong else "")
    space = rng.choice((" ", "", " "))
    if field == "twist":
        unit = rng.choice(("mm", "cm", "rad")) if wrong else rng.choice(("deg", "°", "degrees"))
        return f"{value:+g}{space}{unit}"
    if wrong:
        unit = rng.choice(("inch", "ft", "rad", "degrees", "inches", "m"))
    elif rng.random() < 0.3:
        value /= 10
        unit = rng.choice(("cm", "cm", "centimetres", "centimeters"))
    else:
        unit = rng.choice(("mm", "mm", "mm", "mm", "millimeters", "millimetres"))
    if len(unit) > 2:
        space = " "
    return f"{value:g}{space}{unit}"


def _measurement(field, value, terms, issue, rng):
    a, b, spoken = terms
    label = rng.choice((a, b))
    q = _quantity(field, value, rng, wrong=issue == "unit")
    if issue == "choice":
        other = _quantity(field, _alternative(field, value), rng)
        q = rng.choice((f"{q} or {other}", f"either {q} or {other}", f"{q} vs {other}"))
    suffix = {"drains": "drain holes", "ribs": "spiral ribs"}.get(field, label)
    text = rng.choice((
        f"{q} {suffix}", f"{q} for {label}", f"{q} is the {label}", f"{q} ({label})",
        f"{label} = {q}", f"{label} {q}", f"keep {label} at {q}", f"{label} of {q}",
        spoken.format(q), spoken.format(q),
    ))
    return text, (field, field) if issue == "choice" else (field,)


def _alternative(field, value):
    return value + (1 if field in {"ribs", "drains", "twist"} else 0.1)


def _pair(first, second, values, names, rng):
    a, b = [rng.choice(names[field][:2]) for field in (first, second)]
    x, y = [_quantity(field, values[field], rng) for field in (first, second)]
    phrase = rng.choice((
        f"{a} and {b} are {x} and {y} respectively",
        f"{x} and {y} for {a} and {b} in that order",
        f"{a} / {b} = {x} / {y}",
    ))
    return phrase, (first, second)


def _literal(phrase):
    # Fixed cardinalities such as 4 corners and 2 bushings are never dimensions.
    return phrase, tuple("ignore" for word in phrase.split() if word.isdigit())


def _describe(program: Program, issue: str | None, rng: Random) -> Example:
    family = program.ops[0]
    names = _TERMS[family].copy()
    if family == "plate":
        axes = rng.choice(((), ("length", "width"), tuple(_AXES), (rng.choice(tuple(_AXES)),)))
        names.update({field: _AXES[field] for field in axes})

    values = program.values
    fields = list(values)
    rng.shuffle(fields)
    parts = []
    if issue in {"missing", "choice", "unit", "conflict"}:
        field = fields.pop()
        if issue != "missing":
            parts.append(_measurement(field, values[field], names[field], issue, rng))
        if issue == "conflict":
            other = _alternative(field, values[field])
            parts.append(_measurement(field, other, names[field], None, rng))
    if len(fields) >= 2 and rng.random() < 0.22:
        parts.append(_pair(fields.pop(), fields.pop(), values, names, rng))
    for field in fields:
        parts.append(_measurement(field, values[field], names[field], None, rng))

    features = [rng.choice(_FEATURES[op]) for op in program.ops if op in _FEATURES]
    if issue == "foreign":
        # Reuse an ordinary, supported feature in a family where it is unavailable.
        op = rng.choice([op for op in _FEATURES if op not in _OPTIONS[family]])
        features.append(rng.choice(_FEATURES[op]))
    elif issue == "extra":
        features.append(rng.choice(_EXTRAS))
    elif issue == "negation":
        parts.append(_literal(rng.choice(_NEGATIONS[family])))
    for noun in features:
        parts.append(_literal(rng.choice(("add ", "include ", "I need ", "provide ")) + noun))

    absent = [op for op in _OPTIONS[family] if op not in program.ops]
    if not issue and absent and rng.random() < 0.18:
        parts.append(_literal(_EXCLUSIONS[rng.choice(absent)]))

    subject = rng.choice(_SUBJECTS[family])
    opening = rng.choice((
        "Please draw ", "My part is ", "I want ", "Build ", "Model ", "I need ",
        "Please make ", "I would like ", "The part I have in mind is ",
    ))
    rng.shuffle(parts)
    index = 0 if rng.random() < 0.55 else rng.randrange(len(parts) + 1)
    parts.insert(index, _literal(opening + subject))
    separator = rng.choice(("\n", "\n", ". ", " | ", ", ", "; ", " / ", " — "))
    text = separator.join(phrase for phrase, _ in parts)
    if rng.random() < 0.12:
        text = text.upper()
    roles = tuple(role for _, group in parts for role in group)
    if issue:
        return Example(text, None, ("ignore",) * len(roles))
    return Example(text, program, roles)


def example(i: int) -> Example:
    """Return one indexed training row, independent of order and global RNG state."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    if i < previous.TRAIN_SIZE:
        return previous.example(i)

    rank, offset = divmod(i - previous.TRAIN_SIZE, len(_FAMILIES))
    program = _program(_FAMILIES[offset], rank, Random(67_000_000 + i))
    # Period 25 is coprime to every variant count. Each family sees 600 of each issue.
    slot = (11 * rank + 5) % 25
    issue = _ISSUES[slot] if slot < len(_ISSUES) else None
    return _describe(program, issue, Random(67_200_000 + i))
