"""Blind design requests for generation 66.

Only the public Program type is shared with the system under test. Measurements
are drawn in physical units before any text is written. The reference answers
are independent of both the interpretation and the construction of the parts.
"""

from dataclasses import dataclass
from decimal import Decimal
import random

from formacad.data.design_schema import Program


@dataclass(frozen=True)
class Case:
    text: str
    target: Program | None
    group: str
    family: str


# Each operation has its own vocabulary, including fields that share a name.
# Bounds are inclusive in mm except for the two counts and signed angle.
_FIELDS = {
    "plate": {
        "length": (80, 170, "plate length", "overall length", "length of the plate"),
        "width": (55, 150, "plate width", "overall width", "width of the plate"),
        "thickness": (6, 16, "plate thickness", "stock thickness", "thickness of the plate"),
    },
    "drill": {
        "bore": (
            4,
            9,
            "through hole diameter",
            "corner drill diameter",
            "diameter of each corner hole",
        ),
        "inset": (
            12,
            18,
            "hole center inset from both edges",
            "edge distance to each hole center",
            "common hole inset",
        ),
    },
    "pocket": {
        "diameter": (12, 30, "pocket diameter", "diameter of the recess", "round pocket diameter"),
        "depth": (2, 4, "pocket depth", "depth of the recess", "depth of cut for the pocket"),
    },
    "ring": {
        "diameter": (32, 62, "ring OD", "outside diameter of the ring", "ring outer diameter"),
        "bore": (10, 20, "ring bore diameter", "inside diameter of the ring", "ring ID"),
        "height": (8, 36, "ring height", "axial height of the ring", "ring axial length"),
    },
    "seat": {
        "wall": (4, 9, "radial wall thickness of the seat", "seat wall", "seat wall thickness"),
        "clearance": (
            0.4,
            1,
            "diametral clearance",
            "diametral gap at the fit",
            "clearance across the diameter",
        ),
        "tolerance": (
            0.02,
            0.12,
            "tolerance per mating diameter",
            "tolerance on each mating diameter",
            "individual fit diameter tolerance",
        ),
    },
    "planter": {
        "diameter": (80, 180, "planter diameter", "outside diameter of the pot", "planter body OD"),
        "height": (80, 150, "planter height", "overall height of the pot", "pot height"),
        "wall": (3, 5, "pot wall thickness", "planter wall", "thickness of the side wall"),
        "floor": (
            5,
            14,
            "planter floor thickness",
            "bottom thickness of the pot",
            "pot base thickness",
        ),
    },
    "spiral": {
        "ribs": (4, 16, "rib count", "number of spiral ribs", "number of ribs"),
        "twist": (
            30,
            120,
            "twist angle",
            "total twist of the ribs",
            "rib twist from bottom to top",
        ),
    },
    "drain": {
        "drains": (3, 9, "drain hole count", "number of drains", "number of drainage holes"),
        "bore": (4, 7, "drain diameter", "diameter of each drain hole", "drainage hole bore"),
    },
    "saucer": {
        "clearance": (
            1,
            4,
            "radial clearance to the saucer",
            "saucer gap per side",
            "radial gap around the pot",
        ),
    },
    "shaft": {
        "diameter": (36.1, 42, "shaft diameter", "shaft OD", "outside diameter of the shaft"),
        "length": (
            110,
            170,
            "overall shaft length",
            "shaft length",
            "end to end length of the shaft",
        ),
    },
    "bushings": {
        "wall": (
            3,
            6,
            "radial bushing wall thickness",
            "bushing wall",
            "wall thickness of each bushing",
        ),
        "height": (
            10,
            18,
            "barrel length without the flange",
            "bushing length excluding the flange",
            "axial length of each barrel alone",
        ),
        "flange": (
            2,
            5,
            "axial flange thickness",
            "thickness of each flange",
            "bushing flange thickness",
        ),
        "clearance": (
            0.4,
            1,
            "diametral clearance at each fit",
            "shared diametral gap",
            "common diametral clearance",
        ),
        "tolerance": (
            0.02,
            0.12,
            "tolerance per mating diameter",
            "tolerance on each mating diameter",
            "individual fit diameter tolerance",
        ),
    },
    "housing": {
        "span": (48, 84, "housing length", "axial span of the housing", "housing axial length"),
        "shell": (
            5,
            10,
            "radial housing wall",
            "housing wall thickness",
            "radial thickness of the housing shell",
        ),
    },
    "spacer": {},
}

_REQUESTS = {
    "plate": (
        "I need a rectangular plate.",
        "Start with a flat rectangular plate.",
        "Please lay out a rectangular plate for me.",
        "The blank should be a rectangular plate.",
    ),
    "drill": (
        "Drill through at every corner with equal offsets to the adjacent edges.",
        "Put a through hole at each corner, equally inset from both edges.",
        "I want matching through holes at all the corners with the same edge inset.",
    ),
    "pocket": (
        "Cut a round blind pocket in the center.",
        "Recess the top face with a centered circular pocket.",
        "Add a circular recess right in the middle of the top.",
    ),
    "ring": (
        "Please model a ring and a flush seat around its outside.",
        "I need a ring fitted inside a separate annular seat of the same height.",
        "Fit a ring into a cylindrical seat with both end faces flush.",
        "Make a ring with a matching outer seat, flush at the top and bottom.",
    ),
    "planter": (
        "I'd like a round planter.",
        "Model a cylindrical plant pot, open at the top.",
        "Please make a straight sided circular planter.",
        "I need a cylindrical planter.",
    ),
    "spiral": (
        "Run spiral ribs up the outside.",
        "Give the outside wall a pattern of helical ribs.",
        "Wrap the planter in raised spiral ribs.",
    ),
    "drain": (
        "Include drainage holes in the floor.",
        "Drill evenly spaced drains through the base.",
        "Add a pattern of drain holes in the bottom.",
    ),
    "saucer": (
        "Include a matching saucer.",
        "It should sit in its own round saucer.",
        "Please add a separate saucer to catch the water.",
    ),
    "shaft": (
        "Center a shaft through a bored cylindrical housing. Fit identical flanged bushings from opposite ends with the flanges outside.",
        "I need a shaft centered through a cylindrical housing bore, with a matching pair of bushings flanged on the outer ends.",
        "Make a bored round housing with a centered through shaft and identical opposed bushings. Each flange sits outside the housing.",
    ),
    "bushings": (
        "Use the same clearance and tolerance at both fits.",
        "Match the fit allowances for shaft to bushing and bushing to housing.",
        "Both interfaces share the specified clearance and tolerance.",
    ),
    "spacer": (
        "Fill the space between the inner ends with a sleeve spacer matching the bushing barrel OD and ID.",
        "Add a central sleeve spacer between the bushings, with the same bore and outside diameter as the barrels.",
        "Include a spacer sleeve spanning the gap between the barrels with their same ID and OD.",
    ),
}

# A single extra request that cannot be represented, with the rest of the
# dimensions intact. The foreign feature need not be the last sentence.
_EXTRA = {
    "plate": (
        "Round the outside corners.",
        "Cut a slot along the centerline.",
        "Bevel the underside.",
        "Add a raised rim on top.",
        "Make a hexagonal notch in one edge.",
        "Engrave the part number on the back.",
    ),
    "ring": (
        "Split the ring on one side.",
        "Give the seat a mounting foot.",
        "Put an internal thread in the ring.",
        "Make the outside of the seat hexagonal.",
        "Add a keyway to the ring bore.",
        "Knurl the outside of the seat.",
    ),
    "planter": (
        "Taper the pot toward the floor.",
        "Roll the top lip outward.",
        "Include a carrying handle.",
        "Put an embossed leaf on the front.",
        "Add a removable divider.",
        "Raise the base on short feet.",
    ),
    "shaft": (
        "Cut a keyway along the shaft.",
        "Put a grease port in the housing.",
        "Include a support pedestal.",
        "Thread both ends of the shaft.",
        "Add a retaining clip groove.",
        "Give the housing large cooling fins.",
    ),
}

_ANCHOR = {"plate": "length", "ring": "height", "planter": "floor"}
_COUNTS = {"drains", "ribs"}
_FAULTS = ("missing", "duplicate", "conflicting", "unsupported", "unit")
_AXES = (
    ("X dimension", "Y dimension"),
    ("length", "width"),
    ("size along X", "size along Y"),
    ("plate length", "plate width"),
    ("extent in X", "extent in Y"),
)


def _operations(family, index):
    if family == "ring":
        return ("ring", "seat")
    if family == "shaft":
        return ("shaft", "bushings", "housing") + (("spacer",) if index % 2 else ())
    options = ("drill", "pocket") if family == "plate" else ("spiral", "drain", "saucer")
    return (family, *(op for bit, op in enumerate(options) if index & (1 << bit)))


def _draw(rng, family, field, bounds):
    low, high = bounds
    if field in _COUNTS:
        return rng.randint(low, high)
    if field == "twist":
        return rng.choice((-1, 1)) * rng.randint(low, high)
    scale = 100 if field == "tolerance" or high == 1 else 10
    start, stop = round(low * scale), round(high * scale) + 1
    if field == _ANCHOR.get(family):
        # The split is defined on the physical value before unit conversion.
        return rng.choice(range(start + (3 - start) % 7, stop, 7)) / scale
    return rng.randrange(start, stop) / scale


def _format(rng, field, value, unit):
    if field in _COUNTS:
        return str(value)
    gap = rng.choice((" ", " ", " ", ""))
    if field == "twist":
        return f"{value:+d}{gap}{rng.choice(('deg', 'degrees'))}"
    magnitude = Decimal(str(value)) / (10 if unit == "cm" else 1)
    number = format(magnitude, "f")
    if "." not in number:
        number += ".0"
    return number + (gap + unit if unit else "")


def _join(fragments):
    if len(fragments) < 3:
        return " and ".join(fragments)
    return ", ".join(fragments[:-1]) + ", and " + fragments[-1]


def _write(rng, request, measurements):
    """Mix compact dimension lists with ordinary shop instructions."""
    rng.shuffle(measurements)
    style = rng.randrange(5)
    if style < 2:
        separator = rng.choice((" ", " = "))
        entries = [label + separator + value for label, value in measurements]
        note = rng.choice(("Dimensions requested", "Drawing notes", "My sizes", "Details"))
        body = note + " — " + ", ".join(entries) + "."
    else:
        sentences = []
        while measurements:
            size = rng.randint(2, 3)
            batch, measurements = measurements[:size], measurements[size:]
            if rng.randrange(2):
                start = rng.choice(("Set ", "Make ", "Please set "))
                parts = [f"the {name} to {value}" for name, value in batch]
                if start == "Make ":
                    parts = [f"the {name} {value}" for name, value in batch]
            else:
                start = rng.choice(("Use ", "Allow ", "I'd like "))
                parts = [f"{value} for the {name}" for name, value in batch]
            sentences.append(start + _join(parts) + ".")
        body = " ".join(sentences)
    request.insert(rng.randrange(1, len(request) + 1), body)
    return " ".join(request)


def _make(rng, family, index, group, pair=None):
    ops = _operations(family, index)
    specs = {key: spec for op in ops for key, spec in _FIELDS[op].items()}
    values = {key: _draw(rng, family, key, spec[:2]) for key, spec in specs.items()}
    names = {key: rng.choice(spec[2:]) for key, spec in specs.items()}
    if pair:
        names["length"], names["width"] = _AXES[index % len(_AXES)]
        values["length"], values["width"] = pair

    request = [rng.choice(_REQUESTS[op]) for op in ops if op in _REQUESTS]
    details = request[1:]
    rng.shuffle(details)
    request[1:] = details
    lengths = [key for key in specs if key not in _COUNTS and key != "twist"]
    # Every complete brief has both length units, with independent choices for
    # the remaining measurements. Counts and angles follow separate conventions.
    cm = set(rng.sample(lengths, rng.randint(1, len(lengths) - 1)))
    units = {key: "cm" if key in cm else "mm" for key in specs}
    affected = rng.choice(lengths if group == "unit" else list(specs))
    if group == "missing":
        del names[affected]
    elif group == "unsupported":
        request.insert(rng.randrange(1, len(request) + 1), _EXTRA[family][index % 6])
    elif group == "unit":
        units[affected] = ("", "in", "deg", "mm²", "kg", "mm/cm")[index % 6]

    rows = [(label, _format(rng, key, values[key], units[key])) for key, label in names.items()]
    if group in ("duplicate", "conflicting"):
        second = values[affected]
        if group == "conflicting":
            while second == values[affected]:
                second = _draw(rng, family, affected, specs[affected][:2])
        rows.append((names[affected], _format(rng, affected, second, units[affected])))

    text = _write(rng, request, rows)
    target = Program(ops, values) if group in ("positive", "axis") else None
    return Case(text, target, group, family)


def cases() -> list[Case]:
    """Return 240 ordinary requests, 15 adjacent pairs and 120 must-ask cases."""
    rng = random.Random(660217)
    families = ("plate", "ring", "planter", "shaft")
    panel = [_make(rng, family, i, "positive") for family in families for i in range(60)]
    # Both lengths fall on the same split and can occupy either axis. Leave
    # all text, values, units and presentation fixed except the two labels.
    pool = [n / 10 for n in range(800, 1501) if n % 7 == 3]
    for i in range(15):
        a, b = rng.sample(pool, 2)
        original = _make(rng, "plate", i, "axis", (a, b))
        first, second = _AXES[i % len(_AXES)]
        swapped = original.text.replace(first, "\0").replace(second, first).replace("\0", second)
        other = Program(original.target.ops, {**original.target.values, "length": b, "width": a})
        panel.extend((original, Case(swapped, other, "axis", "plate")))
    for family in families:
        for j, group in enumerate(_FAULTS):
            panel.extend(_make(rng, family, i + 6 * j, group) for i in range(6))
    return panel
