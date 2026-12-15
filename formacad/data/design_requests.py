"""Synthetic construction requests. No weights, prompts from people or evaluation data.

A record is indexed, so the training worker can regenerate it in isolation. Numbers
carry roles in reading order. An ambiguous request supervises only the ask decision.
"""

from dataclasses import dataclass
from random import Random

from formacad.data.design_schema import PROGRAMS, Program, required


@dataclass(frozen=True)
class Example:
    text: str
    target: Program | None
    roles: tuple[str, ...]


TRAIN_SIZE = 60_000
FAMILIES = ("plate", "ring", "planter")
VARIANTS = {
    family: tuple(
        ops
        for ops in PROGRAMS
        if ops[0] == family and not {"spiral", "drain", "saucer"} <= set(ops)
    )
    for family in FAMILIES
}

# One dimension shared by every component in a family, in tenths of a mm.
# Reserve a residue class for evaluation, including all associated assemblies.
ANCHOR = {"plate": ("length", 760, 1600), "ring": ("height", 80, 260), "planter": ("floor", 50, 90)}
TRAIN_ANCHORS = {
    family: tuple(i for i in range(low, high + 1) if i % 7 != 3)
    for family, (_, low, high) in ANCHOR.items()
}


def dimensions(ops: tuple[str, ...], rank: int, anchors: tuple[int, ...], rng: Random) -> Program:
    """Assign a unique pair of base dimensions per rank, then sample the rest."""
    family = ops[0]
    low, high = {"plate": (540, 1000), "ring": (300, 700), "planter": (700, 1400)}[family]
    capacity = len(anchors) * (high - low + 1)
    if not 0 <= rank < capacity:
        raise ValueError("dimension pool exhausted")
    # 7919 is prime and exceeds both radices, so this is a permutation.
    row, col = divmod((rank * 7919 + 173) % capacity, len(anchors))
    primary, secondary = anchors[col] / 10, (low + row) / 10
    if family == "plate":
        values = dict(
            length=primary,
            width=secondary,
            thickness=rng.randint(40, 150) / 10,
            bore=rng.randint(30, 90) / 10,
            inset=rng.randint(90, 160) / 10,
            diameter=rng.randint(120, 240) / 10,
            depth=rng.randint(10, 30) / 10,
        )
    elif family == "ring":
        values = dict(
            height=primary,
            diameter=secondary,
            bore=rng.randint(100, 220) / 10,
            wall=rng.randint(30, 80) / 10,
            clearance=rng.randint(30, 100) / 100,
            tolerance=rng.randint(2, 10) / 100,
        )
    else:
        values = dict(
            floor=primary,
            diameter=secondary,
            height=rng.randint(600, 1600) / 10,
            wall=rng.randint(20, 50) / 10,
            ribs=rng.randint(4, 16),
            twist=rng.choice((-1, 1)) * rng.randint(30, 120),
            drains=rng.randint(3, 9),
            bore=rng.randint(30, 70) / 10,
            clearance=rng.randint(10, 40) / 10,
        )
    return Program(ops, {name: values[name] for name in required(ops)})


def quantity(name: str, value: float, rng: Random) -> str:
    if name in {"ribs", "drains"}:
        return str(int(value))
    if name == "twist":
        return f"{value:+g} deg"
    if rng.random() < 0.18:
        return f"{value / 10:g} cm"
    return f"{value:g} mm"


_SUBJECTS = {
    "plate": ("a rectangular plate", "a flat plate", "a mounting plate"),
    "ring": (
        "a ring in a coaxial seat of equal height",
        "a ring with a matching seat, flush at both ends",
        "a ring and a concentric sleeve of the same height",
    ),
    "planter": ("a cylindrical planter", "a round flowerpot", "a straight sided pot"),
}
_FEATURES = {
    "drill": ("drill through at every corner", "add corner through holes", "use 4 corner holes"),
    "pocket": (
        "cut a central circular pocket",
        "recess the top at the center",
        "add a round pocket",
    ),
    "spiral": ("add spiral relief", "use raised spiral ribs", "give the outside a spiral pattern"),
    "drain": ("drill through the floor for drainage", "add drain holes", "add a ring of drains"),
    "saucer": ("include a matching saucer", "add a fitted tray", "make a saucer for it"),
}

# A label can precede or follow a numeric value. Qualify similar dimensions
# explicitly, in particular ring vs seat and radial vs diametral gaps.
_LABELS = {
    "length": ("length {}", "{} long", "plate length {}", "make it {} long"),
    "width": ("width {}", "{} wide", "plate width {}", "make it {} wide"),
    "thickness": ("thickness {}", "{} thick", "plate thickness {}", "keep it {} thick"),
    "inset": ("inset {}", "hole offset {}", "{} edge inset", "{} from each edge"),
    "depth": ("pocket depth {}", "{} deep", "recess depth {}", "cut {} deep"),
    "height": ("height {}", "{} tall", "{} high", "set the height to {}"),
    "floor": ("floor {}", "base thickness {}", "{} floor", "{} thick bottom"),
    "ribs": ("{} ribs", "{} raised ribs", "rib count {}", "use {} spiral ribs"),
    "twist": ("twist {}", "total twist {}", "{} twist", "turn through {}"),
    "drains": ("{} drains", "{} drain holes", "drain count {}", "make {} drainage holes"),
    "tolerance": (
        "symmetric tolerance {} per mating diameter",
        "{} tolerance on each mating diameter",
        "both mating diameters have tolerance {}",
    ),
    ("plate", "diameter"): ("pocket diameter {}", "{} diameter pocket", "recess diameter {}"),
    ("plate", "bore"): ("hole diameter {}", "corner bore {}", "{} diameter corner holes"),
    ("ring", "diameter"): ("ring OD {}", "ring outer diameter {}", "{} outside diameter ring"),
    ("ring", "bore"): ("ring ID {}", "{} ring bore", "ring inside diameter {}"),
    ("ring", "wall"): ("seat wall {}", "{} sleeve wall", "seat wall thickness {}"),
    ("ring", "clearance"): ("diametral clearance {}", "{} diametral play", "diameter gap {}"),
    ("planter", "diameter"): ("outer diameter {}", "{} OD", "pot outside diameter {}"),
    ("planter", "bore"): ("drain diameter {}", "drain bore {}", "{} diameter drain holes"),
    ("planter", "wall"): ("wall {}", "{} walls", "wall thickness {}", "{} wall thickness"),
    ("planter", "clearance"): ("radial clearance {}", "{} radial gap", "saucer gap per side {}"),
}
_EXTRAS = (
    "emboss a logo",
    "round every edge",
    "add a threaded stud",
    "make a hexagonal cutout",
    "include a hinged lid",
    "apply a bevel",
    "also add a handle",
    "add a rectangular slot",
)


def describe(program: Program, issue: str | None, rng: Random) -> Example:
    family = program.ops[0]
    start = rng.choice(("Make", "Design", "I want", "Please model", "Draw", "I need", "Create"))
    subject = rng.choice(_SUBJECTS[family])
    clauses = []
    for op in program.ops[1:]:
        if op != "seat":
            phrase = rng.choice(_FEATURES[op])
            clauses.append((phrase, ("ignore",) if "4" in phrase else ()))
    changed = rng.choice(tuple(program.values))
    for role, value in program.values.items():
        if role == changed and issue == "missing":
            continue
        labels = _LABELS[role] if role in _LABELS else _LABELS[(family, role)]
        label = rng.choice(labels)
        clauses.append((label.format(quantity(role, value, rng)), (role,)))
        if role == changed and issue == "conflict":
            other = value + (1 if role in {"ribs", "drains", "twist"} else 0.1)
            clauses.append((label.format(quantity(role, other, rng)), (role,)))
    if issue == "unsupported":
        clauses.append((rng.choice(_EXTRAS), ()))
    rng.shuffle(clauses)
    sep = rng.choice((", ", ". ", "; ", "\n"))
    body = sep.join(phrase for phrase, _ in clauses)
    roles = tuple(role for _, names in clauses for role in names)
    text = f"{start} {subject}. {body}."
    if issue is not None:
        return Example(text, None, ("ignore",) * len(roles))
    return Example(text, program, roles)


def example(i: int) -> Example:
    """60,000 requests, 17,000 complete and 3,000 clarification cases per family."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    rng = Random(65_000_000 + i)
    family = FAMILIES[i % 3]
    ops = rng.choice(VARIANTS[family])
    program = dimensions(ops, i // 3, TRAIN_ANCHORS[family], rng)
    issue = {0: "missing", 1: "conflict", 2: "unsupported"}.get(i % 20)
    return describe(program, issue, rng)
