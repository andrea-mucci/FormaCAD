"""Frozen synthetic English holdout. For final evaluation only.

The first 120 rows are 40 plates, 40 ring/seat pairs and 40 planters.
The remaining blocks of 20 require clarification for an omission, a
contradiction or an extra operation outside the language, respectively.
"""

from collections.abc import Iterator
from decimal import Decimal
from hashlib import sha256

from formacad.data.design_schema import PROGRAMS, Program, required


_FAMILIES = ("plate", "ring", "planter")
_MARKERS = ("length", "height", "floor")

# Dimensions below are integral hundredths of a millimetre. Counts and
# signed angles use their native units. The last number is the increment.
_RANGES = {
    "plate": {
        "length": (9705, 15905, 100),
        "width": (6000, 9550, 50),
        "thickness": (450, 1500, 25),
        "bore": (300, 900, 10),
        "inset": (900, 1600, 25),
        "diameter": (1200, 2400, 50),
        "depth": (100, 300, 10),
    },
    "ring": {
        "diameter": (3000, 7000, 25),
        "bore": (1000, 2200, 25),
        "height": (805, 2505, 100),
        "wall": (300, 800, 10),
        "clearance": (30, 100, 5),
        "tolerance": (2, 10, 1),
    },
    "planter": {
        "diameter": (7000, 14000, 50),
        "height": (6000, 16000, 50),
        "wall": (200, 500, 10),
        "floor": (505, 805, 100),
        "ribs": (4, 16, 1),
        "twist": (30, 120, 1),
        "drains": (3, 9, 1),
        "bore": (300, 700, 10),
        "clearance": (100, 400, 10),
    },
}

# Independently worded drawing labels, noun phrases and prose instructions.
_TERMS = {
    "plate": {
        "length": ("Length along X", "a length of {}", "Make it {} long."),
        "width": ("Width along Y", "a width of {}", "It should be {} wide."),
        "thickness": ("Stock thickness", "{} thick stock", "Use a plate thickness of {}."),
        "bore": ("Hole diameter", "{} diameter holes", "Each hole should be {} across."),
        "inset": (
            "Hole center inset from both edges",
            "hole centers {} from both adjacent edges",
            "Locate each hole center {} from each adjoining edge.",
        ),
        "diameter": (
            "Pocket diameter", "a {} diameter pocket", "Give the pocket a diameter of {}."
        ),
        "depth": ("Pocket depth", "a pocket depth of {}", "Cut the pocket {} deep."),
    },
    "ring": {
        "diameter": ("Ring OD", "a ring outside diameter of {}", "The ring OD is {}."),
        "bore": ("Ring ID", "a {} ring bore", "Set the inner diameter of the ring to {}."),
        "height": ("Height of both parts", "a common height of {}", "Both parts stand {} tall."),
        "wall": (
            "Radial seat wall", "a {} seat wall measured radially", "Make the seat wall {} thick."
        ),
        "clearance": (
            "Diametral clearance", "{} diametral clearance", "Allow {} of diametral clearance."
        ),
        "tolerance": (
            "Symmetric tolerance per mating diameter",
            "a symmetric tolerance of {} on each mating diameter",
            "Use a symmetric tolerance of {} for each mating diameter.",
        ),
    },
    "planter": {
        "diameter": (
            "Cylinder OD", "a body OD of {}", "The body has an outside diameter of {}."
        ),
        "height": ("Planter height", "a planter height of {}", "Make the planter {} tall."),
        "wall": ("Wall thickness", "{} thick walls", "Set the wall thickness to {}."),
        "floor": ("Floor thickness", "a {} thick floor", "Use {} for the floor thickness."),
        "ribs": ("Rib count", "{} spiral ribs", "There should be {} ribs."),
        "twist": ("Rib twist", "{} of rib twist", "Give the ribs a twist of {}."),
        "drains": ("Drain count", "{} drain holes", "Include {} drains."),
        "bore": ("Drain diameter", "{} diameter drains", "Each drain is {} in diameter."),
        "clearance": (
            "Radial saucer clearance",
            "{} radial clearance in the saucer",
            "Allow {} radial clearance inside the saucer.",
        ),
    },
}

# Each extra requirement changes the geometry in a way no legal program can express.
_EXTRAS = {
    "plate": (
        "Round the outside corners to a radius of 3mm.",
        "Add a 1mm chamfer along the upper perimeter.",
        "Cut a 6mm wide slot through the middle of the left edge.",
        "Engrave the word NORTH on the top face.",
        "Include a raised border around the top face.",
        "Cut a dovetail groove in the underside.",
        "Make the underside corrugated.",
    ),
    "ring": (
        "Cut a straight keyway into the ring bore.",
        "Add a mounting flange to the seat.",
        "Thread the inside of the ring.",
        "Give the outer face of the seat a hexagonal profile.",
        "Split the seat with a radial slit.",
        "Cut a circumferential groove around the outside of the seat.",
        "Add a retaining lip at the top of the seat.",
    ),
    "planter": (
        "Add 2 carrying handles at the rim.",
        "Include a raised leaf motif on the outside.",
        "Give the planter a rolled rim.",
        "Build in a separate water reservoir.",
        "Add a full height partition down the middle.",
        "Cut 2 windows into the side wall.",
        "Put a pouring spout at the rim.",
    ),
}


def _key(row: int, field: str, purpose: str) -> int:
    # Stable across processes and independent of the host random implementation.
    return int.from_bytes(sha256(f"blind|{row}|{field}|{purpose}".encode()).digest()[:8], "big")


def _quantity(row: int, family: str, field: str, alternative: bool = False) -> int:
    lo, hi, step = _RANGES[family][field]
    size = (hi - lo) // step + 1
    index = _key(row, field, "dimension") % size
    if alternative:
        index = (index + size // 2) % size
    value = lo + index * step
    if field == "twist" and _key(row, field, "direction") % 2:
        value = -value
    return value


def _format(row: int, family: str, field: str, value: int) -> str:
    if field in ("ribs", "drains"):
        return str(value)
    if field == "twist":
        return f"{value:+d}deg"
    marker = _MARKERS[_FAMILIES.index(family)]
    cm = field != marker and _key(row, field, "units") % 4 == 0
    return str(Decimal(value) / (1000 if cm else 100)) + ("cm" if cm else "mm")


def _join(items: list[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _part(ops: tuple[str, ...]) -> str:
    base = {
        "plate": "a rectangular plate",
        "ring": "a ring and its coaxial seat",
        "planter": "a cylindrical planter",
    }[ops[0]]
    names = {
        "drill": "4 corner through holes",
        "pocket": "a centered circular pocket on top",
        "spiral": "raised spiral ribs",
        "drain": "floor drains",
        "saucer": "a matching saucer",
    }
    extras = [names[op] for op in ops[1:] if op in names]
    return base + (" with " + _join(extras) if extras else "")


def _request(style: int, ops: tuple[str, ...], specs: list[tuple[str, str]]) -> str:
    part = _part(ops)
    terms = _TERMS[ops[0]]
    if style == 0:
        body = _join([terms[k][1].format(v) for k, v in specs])
        return f"Please draw {part}. Use {body}."
    if style == 1:
        body = "\n".join(f"- {terms[k][0]} = {v}" for k, v in specs)
        return f"Model {part} to this specification.\n{body}"
    if style == 2:
        body = " ".join(terms[k][2].format(v) for k, v in specs)
        return f"Could you make {part}? {body}"
    if style == 3:
        body = " | ".join(f"{terms[k][0]} {v}" for k, v in specs)
        return f"CAD request for {part}\n{body}"
    body = "\n".join(f"* {terms[k][1].format(v)}" for k, v in specs)
    return f"I need {part}. Here are the specs.\n{body}"


def samples() -> Iterator[tuple[str, Program | None]]:
    """Yield the fixed, ordered holdout, regenerating all values on every call."""
    for row in range(180):
        if row < 120:
            group = -1
            family_id, offset = divmod(row, 40)
        else:
            group, slot = divmod(row - 120, 20)
            family_id = (slot + group) % 3
            offset = 40 + group * 7 + slot // 3
        family = _FAMILIES[family_id]
        variants = [ops for ops in PROGRAMS if ops[0] == family]
        cycle, variant = divmod(offset, len(variants))
        ops = variants[variant]
        fields = required(ops)
        raw = {field: _quantity(row, family, field) for field in fields}
        specs = [(k, _format(row, family, k, v)) for k, v in raw.items()]
        target = None
        if group == -1:
            values = {
                k: v if k in ("twist", "ribs", "drains") else v / 100
                for k, v in raw.items()
            }
            target = Program(ops, values)
        elif group == 0:
            specs.pop(_key(row, family, "omit") % len(fields))
        elif group == 1:
            k = fields[_key(row, family, "conflict") % len(fields)]
            specs.append((k, _format(row, family, k, _quantity(row, family, k, True))))
        specs.sort(key=lambda pair: _key(row, *pair))
        text = _request((cycle + variant) % 5, ops, specs)
        if group == 2:
            text += "\n" + _EXTRAS[family][slot // 3]
        yield text, target
