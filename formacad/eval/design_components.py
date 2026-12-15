"""Frozen synthetic component challenge. For evaluation only.

Six styles cross all fifteen construction programs. Every complete description
has a minimally changed counterpart requiring clarification. All dimensions
come from the independent formulas below. No training examples or parsers are
used to write the requests. Angles describe travel from bottom to top when
viewed from above. The sign of counterclockwise rotation is positive.
"""

from decimal import Decimal
from hashlib import sha256

from formacad.data.design_schema import Program, required


# Ordered by option bits, independently of any training or decoder ordering.
_OPTIONS = {
    "plate": ("drill", "pocket"),
    "ring": (),
    "shaft": ("spacer",),
    "planter": ("spiral", "drain", "saucer"),
}


def _drawing(family, style, slot):
    """Eight drawings per style. The main dimension ends in seven microns."""
    index = 8 * style + slot
    variant = (slot + 3 * style) % 8
    ops = ("ring", "seat") if family == "ring" else (family,)
    if family == "shaft":
        ops += ("bushings", "housing")
    ops += tuple(op for i, op in enumerate(_OPTIONS[family]) if variant & (1 << i))

    def dimension(base, cycle):
        return (base * 1000 + (index * 17 % cycle) * 1000 + 10 * index + 7) / 1000

    def tenths(base, spread, stride):
        return (base + (index * stride) % spread) / 10

    if family == "plate":
        values = dict(
            length=dimension(115, 49),
            width=tenths(700, 301, 31),
            thickness=tenths(80, 63, 23),
            bore=tenths(46, 37, 7),
            inset=tenths(105, 50, 9),
            diameter=tenths(295, 182, 13),
            depth=tenths(20, 33, 5),
        )
    elif family == "planter":
        # Each spiral variant appears in both directions. Each saucer
        # variant appears with direct and converted clearance instructions.
        sign = -1 if (style + variant // 2) % 2 else 1
        values = dict(
            diameter=dimension(91, 48),
            height=tenths(1100, 490, 47),
            wall=tenths(28, 12, 5),
            floor=tenths(45, 17, 7),
            ribs=6 + index % 7,
            twist=sign * (48 + (7 * index) % 63),
            drains=3 + (index * 3) % 5,
            bore=tenths(36, 24, 11),
            clearance=tenths(21, 12, 5),
        )
    else:
        values = dict(clearance=(28 + 2 * (index % 9)) / 100, tolerance=(2 + index % 4) / 100)
        if family == "ring":
            values.update(
                diameter=dimension(51, 24),
                bore=tenths(225, 141, 13),
                height=tenths(105, 93, 7),
                wall=tenths(40, 35, 9),
            )
        else:
            values.update(
                diameter=dimension(19, 13),
                length=tenths(1230, 266, 47),
                wall=tenths(30, 13, 3),
                height=tenths(165, 71, 13),
                flange=tenths(20, 10, 3),
                shell=tenths(47, 28, 9),
                span=tenths(705, 236, 19),
            )
    return Program(ops, {key: values[key] for key in required(ops)})


_SUBJECTS = {
    "plate": (
        "Model a rectangular plate for me",
        "RECTANGULAR BASE PLATE",
        "I need a flat rectangular mounting plate",
        "Rectangular plate, finished sizes",
        "Please lay out a rectangular plate",
        "Start with a rectangular blank for the plate",
    ),
    "ring": (
        "Model a ring inside a round seat with the ends flush",
        "RING AND SEAT, CONCENTRIC AND FLUSH",
        "I need a ring nested in a cylindrical sleeve of equal height",
        "Concentric ring and seat, same axial length",
        "Please fit a ring in a round holder, flush at both ends",
        "Put a ring and its outer collar on the same axis with their faces flush",
    ),
    "shaft": (
        "Centre a shaft in a housing with a matching bush at each end, flanges outside",
        "CENTERED SHAFT IN HOUSING, OPPOSED BUSHINGS WITH OUTWARD FLANGES",
        "I need a centred shaft and a round housing with identical flanged bushes facing out",
        "Shaft centred through housing, matching bushes at opposite ends with external flanges",
        "Please put a shaft centrally in a tube with equal bushings flanged out at both ends",
        "Run a shaft through a tubular housing with equal projections and opposed bushes flanged out",
    ),
    "planter": (
        "Model a cylindrical planter",
        "STRAIGHT SIDED ROUND PLANT POT",
        "I need a round planter with vertical sides",
        "Cylindrical flowerpot, finished sizes",
        "Please draw a cylindrical pot for a plant",
        "Start with a cylindrical planter",
    ),
}

_FEATURES = {
    "drill": ("one through hole at each corner", "four corner through holes"),
    "pocket": ("a central round blind pocket on top", "a circular recess in the top centre"),
    "spiral": ("raised spiral ribs outside", "helical ribs on the exterior"),
    "drain": ("a ring of evenly spaced drains in the base", "a circular pattern of drain holes"),
    "saucer": ("a saucer underneath", "a matching saucer"),
    "spacer": (
        "a matching spacer between the bushes",
        "a spacer sleeve filling the gap between bushes",
    ),
}

# A short drawing label and a longer description for the same measurement.
_LABELS = {
    "plate": {
        "length": ("plate length", "length along X"),
        "width": ("plate width", "width along Y"),
        "thickness": ("plate thickness", "thickness of the stock"),
        "bore": ("hole diameter", "diameter of each through hole"),
        "inset": (
            "hole centre inset from both edges",
            "distance from both edges to each hole centre",
        ),
        "diameter": ("pocket diameter", "diameter of the recess"),
        "depth": ("pocket depth", "depth of the recess"),
    },
    "ring": {
        "diameter": ("ring OD", "outside diameter of the ring"),
        "bore": ("ring ID", "bore of the ring"),
        "wall": ("seat wall", "wall thickness of the outer sleeve"),
        "height": ("common height", "height of both parts"),
    },
    "shaft": {
        "diameter": ("shaft OD", "diameter of the shaft"),
        "length": ("shaft length", "overall length of the shaft"),
        "wall": ("bush wall", "wall thickness of each bushing"),
        "height": ("bush insertion depth", "barrel length of each bush"),
        "flange": ("flange thickness", "thickness of each flange"),
        "span": ("housing length", "length of the housing"),
        "shell": ("housing wall", "wall thickness of the housing"),
    },
    "planter": {
        "diameter": ("body OD", "outside diameter of the pot body"),
        "height": ("pot height", "height of the planter"),
        "wall": ("side wall thickness", "thickness of the sides"),
        "floor": ("floor thickness", "thickness of the bottom"),
        "bore": ("drain diameter", "diameter of each drain"),
        "ribs": ("rib count", "number of ribs"),
        "drains": ("drain count", "number of drains"),
    },
}
_EXTRA = {
    "plate": ("round all four corners", "add a slot along one edge"),
    "ring": ("put a groove inside the ring", "include a keyway in the ring bore"),
    "shaft": ("add a shoulder on the shaft", "give the shaft a threaded end"),
    "planter": ("add two handles at the rim", "put a pouring lip on the rim"),
}


def _basis(family, style, slot):
    if family == "planter":
        variant = (slot + 3 * style) % 8
        return "diametral" if (style + variant) % 2 else "radial"
    return "diametral" if (slot // 2 + style) % 2 else "radial"


def _field(program, key, style, slot):
    family = program.ops[0]
    value = program.values[key]
    if key == "twist":
        direction = "clockwise" if value < 0 else "counterclockwise"
        amount = f"{abs(value):g} degrees {direction}"
        label = "rib twist from bottom to top as seen from above"
    elif key == "tolerance":
        label = "tolerance on each mating diameter"
        symbol = ("±", "+/- ", "±")[style % 3]
        amount = f"{symbol}{value:g} mm"
    elif key == "clearance":
        basis = _basis(family, style, slot)
        label = (
            basis
            + " clearance"
            + {
                "ring": " between ring and seat",
                "shaft": " at both fits",
                "planter": " inside the saucer",
            }[family]
        )
        gap = Decimal(str(value))
        if family == "planter" and basis == "diametral":
            gap *= 2
        if family != "planter" and basis == "radial":
            gap /= 2
        amount = f"{gap.normalize():f} mm"
    else:
        short, long = _LABELS[family][key]
        label = long if style in (2, 5) else short
        if key in ("ribs", "drains"):
            amount = str(value)
        elif key in ("height", "width", "length", "span") and (slot + style) % 3 == 2:
            amount = f"{Decimal(str(value)).scaleb(-1).normalize():f} cm"
        else:
            amount = f"{value:g} mm"
    return label, amount


def _clause(label, amount, style, index):
    if style == 0:
        return f"set the {label} to {amount}"
    if style == 1:
        return f"{label}: {amount}"
    if style == 2:
        return f"{amount} for the {label}"
    if style == 3:
        return f"{amount} ({label})" if index % 2 else f"{label} = {amount}"
    if style == 4:
        count_label = {"rib count": "ribs", "drain count": "drains"}.get(label, label)
        return f"{amount} {count_label}"
    return f"the {label} is {amount}" if index % 2 else f"use {amount} for the {label}"


def _negative(program, style, slot, keys):
    """Change one condition. Contradictions retain the original instruction."""
    family = program.ops[0]
    if family == "planter":
        variant = (slot + 3 * style) % 8
        # Reserve one spiral and one saucer per style for conflicts.
        spiral = (1, 3, 5, 7, 3, 5)[style]
        saucer = (4, 5, 6, 4, 7, 6)[style]
        rest = [v for v in range(8) if v not in (spiral, saucer)]
        case = [spiral, saucer, *rest[style:], *rest[:style]].index(variant)
    else:
        case = (slot + 4 * style) % 8
    if case == 0 and family == "planter":
        other = "counterclockwise" if program.values["twist"] < 0 else "clockwise"
        return "direction", None, f"also twist {other} from bottom to top seen from above"
    if case == (1 if family == "planter" else 0) and family != "plate":
        opposite = "radial" if _basis(family, style, slot) == "diametral" else "diametral"
        _, amount = _field(program, "clearance", style, slot)
        return "basis", None, f"also require {amount} {opposite} clearance"
    if case in (2, 3, 4):
        return "missing", keys[(style + case) % len(keys)], None
    if case in (5, 6):
        return "unsupported", None, _EXTRA[family][case - 5]
    key = "length" if family == "plate" else "diameter"
    label = _LABELS[family][key][0]
    return "conflict", None, f"also require {label} of {program.values[key] + 4:g} mm"


def _pair(family, style, slot):
    program = _drawing(family, style, slot)
    subject = _SUBJECTS[family][style]
    features = ["include " + _FEATURES[op][style % 2] for op in program.ops if op in _FEATURES]
    # Keep order independent of the global random state and Python's hash seed.
    keys = sorted(program.values, key=lambda k: sha256(f"{style}:{slot}:{k}".encode()).digest())
    clauses = {
        key: _clause(*_field(program, key, style, slot), style, i) for i, key in enumerate(keys)
    }
    issue, omitted, extra = _negative(program, style, slot, keys)
    separator = (". ", "\n", ", ", " | ", "; ", ". ")[style]

    def render(skip=None, add=None):
        lines = [subject, *features, *(v for k, v in clauses.items() if k != skip)]
        if add:
            lines.append(add)
        if style in (0, 5):
            return ". ".join(line[0].upper() + line[1:] for line in lines) + "."
        if style == 1:
            return separator.join(lines).upper()
        return separator.join(lines)

    return program, render(), render(omitted, extra), issue, omitted


def _pairs():
    for family in _OPTIONS:
        for style in range(6):
            for slot in range(8):
                yield family, style, _pair(family, style, slot)


def records():
    """Return 192 complete / clarification pairs in stable alternating order."""
    rows = []
    for pair, (family, style, example) in enumerate(_pairs()):
        program, complete, negative, issue, _ = example
        meta = dict(family=family, style=style, pair=pair)
        rows.append(dict(text=complete, target=program, issue="complete", **meta))
        rows.append(dict(text=negative, target=None, issue=issue, **meta))
    return rows


def omitted_fields() -> dict[int, str]:
    """Evaluation-only answer key, excluded from the input records."""
    fields = {}
    for pair, (_, _, example) in enumerate(_pairs()):
        omitted = example[-1]
        if omitted is not None:
            fields[pair] = omitted
    return fields
