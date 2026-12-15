"""Frozen synthetic text transfer probes. Kept off the training worker.

Ordinary changes dimensions. Wording also changes the phrasing source. Composition
uses familiar clauses for a conjunction absent from training. The three ask sets
isolate a missing dimension, contradictory values or an out-of-scope operation.
"""

from random import Random

from formacad.data.design_requests import (
    ANCHOR,
    FAMILIES,
    VARIANTS,
    Example,
    describe,
    dimensions,
    quantity,
)
from formacad.data.design_schema import Program

SIZES = dict(ordinary=600, wording=600, composition=300, missing=150, conflict=150, unsupported=150)
SPLITS = tuple(SIZES)
COMPOSED = ("planter", "spiral", "drain", "saucer")
_HELD = {
    family: tuple(i for i in range(low, high + 1) if i % 7 == 3)
    for family, (_, low, high) in ANCHOR.items()
}

# These prompts are synthetic, not an independent sample from humans.
_OPENERS = {
    "plate": (
        "Could you lay out a plate for my jig?",
        "For this bracket I need a rectangular mounting plate.",
        "Start from a plate with straight edges.",
    ),
    "ring": (
        "Fit a ring inside a sleeve. Both should finish level at the ends.",
        "Please size a ring and its coaxial seat with the same axial length.",
        "I need a slip fit between a ring and a surrounding sleeve of equal height.",
    ),
    "planter": (
        "I'd like a round planter with vertical sides.",
        "Could you draw a cylindrical pot for my herbs?",
        "Begin with a hollow flowerpot with parallel walls.",
    ),
}
_OPTIONS = {
    "drill": ("pierce all four corners", "I want through holes in the corners"),
    "pocket": (
        "sink a round recess into the middle of the top",
        "machine a circular center pocket",
    ),
    "spiral": ("wind raised ribs around the outside", "decorate the outside with a spiral relief"),
    "drain": ("the base needs drainage", "let the water out through the bottom holes"),
    "saucer": ("sit it in a matching tray", "a saucer should catch water below it"),
}
_PHRASING = {
    "length": ("along X the length should be {}", "allow {} for the long side", "X span {}"),
    "width": ("set the width at {}", "leave it {} wide along Y", "Y span {}"),
    "thickness": ("a thickness of {}", "{} thick stock", "use {} material"),
    "inset": ("offset each center by {} from both sides", "edge to center {}", "inset by {}"),
    "depth": ("bring the pocket down {}", "stop at a depth of {}", "take a {} deep cut"),
    "height": ("aim for a height of {}", "stand {} tall overall", "{} from bottom to top"),
    "floor": ("allow {} for the floor", "leave a base {} thick", "bottom slab {}"),
    "ribs": ("repeat the rib {} times", "space {} ribs evenly", "give me {} ridges"),
    "twist": ("the ribs turn by {}", "twist by {} overall", "signed sweep {}"),
    "drains": (
        "provide {} drain openings",
        "I want {} holes in the floor",
        "space {} drains evenly",
    ),
    "tolerance": (
        "apply a tolerance of {} either way to each mating diameter",
        "permit {} of symmetric error on each mating diameter",
        "hold each fit diameter within {} of nominal",
    ),
    ("plate", "diameter"): ("use a pocket of diameter {}", "make the recess {} across"),
    ("plate", "bore"): ("each through hole measures {} across", "use a {} drill"),
    ("ring", "diameter"): ("start with a ring of OD {}", "the ring measures {} across the outside"),
    ("ring", "bore"): ("leave a {} bore in the ring", "the inner diameter of the ring is {}"),
    ("ring", "wall"): ("leave {} for the seat wall", "make the sleeve {} thick radially"),
    ("ring", "clearance"): ("allow {} clearance on diameter", "oversize the seat bore by {}"),
    ("planter", "diameter"): (
        "use {} for the plain cylinder OD",
        "the outer diameter should be {}",
    ),
    ("planter", "bore"): ("give each drain a diameter of {}", "each drain measures {} across"),
    ("planter", "wall"): ("keep the sides {} thick", "give it a wall of {}"),
    ("planter", "clearance"): ("allow {} of radial play", "leave a margin of {} on each side"),
}

# Out-of-scope requests include both unfamiliar operations on supported bases
# and requests without any supported base. Their operations never appear in training.
_OUTSIDE = (
    "add a dovetail channel down the middle",
    "integrate snap fasteners",
    "engrave a serial number",
    "create flutes along the rim",
    "cut an internal keyway",
    "add two alignment dowels",
)


def _reword(program: Program, rng: Random) -> Example:
    family = program.ops[0]
    clauses = []
    for op in program.ops[1:]:
        if op != "seat":
            clauses.append((rng.choice(_OPTIONS[op]), None))
    for role, value in program.values.items():
        labels = _PHRASING[role] if role in _PHRASING else _PHRASING[(family, role)]
        clauses.append((rng.choice(labels).format(quantity(role, value, rng)), role))
    rng.shuffle(clauses)
    body = rng.choice((", then ", ". ", ", ", "\n")).join(phrase for phrase, _ in clauses)
    roles = tuple(role for _, role in clauses if role is not None)
    return Example(f"{rng.choice(_OPENERS[family])} {body}.", program, roles)


def _unsupported(i: int, program: Program, rng: Random) -> Example:
    if i % 9 not in (0, 4, 8):
        request = describe(program, None, rng)
        return Example(
            f"{request.text} Also {rng.choice(_OUTSIDE)}.", None, ("ignore",) * len(request.roles)
        )
    diameter = f"{20 + i} mm"
    text = rng.choice(
        (
            "I want meshing gears with a pinion pitch diameter of {}.",
            "Please create a sphere of diameter {}.",
            "Build a curved support with a {} mounting boss.",
            "Sweep a {} round tube along an S bend.",
        )
    ).format(diameter)
    return Example(text, None, ("ignore",))


def case(split: str, i: int) -> Example:
    if split not in SPLITS or type(i) is not int or not 0 <= i < SIZES[split]:
        raise ValueError("invalid design evaluation index")
    rank = sum(SIZES[key] for key in SPLITS[: SPLITS.index(split)]) + i
    rng = Random(66_000_000 + rank)
    family = "planter" if split == "composition" else FAMILIES[i % 3]
    ops = COMPOSED if split == "composition" else rng.choice(VARIANTS[family])
    program = dimensions(ops, rank, _HELD[family], rng)
    if split == "wording":
        return _reword(program, rng)
    if split == "unsupported":
        return _unsupported(i, program, rng)
    issue = split if split in {"missing", "conflict"} else None
    return describe(program, issue, rng)
