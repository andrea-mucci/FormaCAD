"""Frozen synthetic drawing pairs for evaluation only.

Two descriptions in each shaft or planter twin differ solely by exchanging
the values on two thickness labels. Each complete drawing also has one
minimal negative. The matched negative belongs to the same sampling unit
as its drawing, and both twins must stay together when resampling.
"""

from decimal import Decimal

from formacad.data.design_schema import Program, required


# Complete drawings per style. Twin indices are local to a family.
_COUNTS = {"shaft": 16, "planter": 8, "ring": 4, "plate": 4}
_EXCHANGE = {"shaft": "shell", "planter": "floor"}
_INTRO = {
    "shaft": (
        "Build a centred shaft assembly with a housing and flanged bushes facing out",
        "Housing with a shaft centred in opposing flanged bushings, flanges outside",
        "I need a shaft through a housing, equal ends and two bushes flanged outwards",
        "Fit a shaft centrally in a casing with identical bushes, flanges on the outside",
        "Coaxial shaft and housing, equal overhangs, a bush flanged out at each end",
        "Please draw a housing with a centered shaft and two outward facing flanged bushings",
    ),
    "planter": (
        "Build a cylindrical plant pot",
        "Cylindrical planter for a windowsill",
        "I need a round flowerpot with straight sides",
        "Draw a cylindrical planter",
        "Round planter with vertical walls",
        "Please model a cylindrical pot for herbs",
    ),
    "ring": (
        "Build a flush ring and seat assembly",
        "Ring in a concentric sleeve, faces flush",
        "I need a ring nested flush in a circular seat",
        "Fit a ring flush inside a round seat",
        "Coaxial ring and seat with flush ends",
        "Please draw a ring flush in an outer sleeve",
    ),
    "plate": (
        "Build a rectangular base plate",
        "Rectangular mounting plate",
        "I need a rectangular plate",
        "Draw a flat rectangular plate",
        "Rectangular support plate",
        "Please model a rectangular plate",
    ),
}
_OPTIONS = {
    "spacer": "include a matching spacer between the bushes",
    "spiral": "add raised spiral ribs outside",
    "saucer": "include a matching saucer underneath",
    "drain": "add a circle of evenly spaced drains in the floor",
    "drill": "drill a through hole at each corner",
    "pocket": "cut a round blind pocket in the centre of the top",
}
_EXTRA = {
    "shaft": ("cut a keyway along the shaft", "add mounting feet to the housing"),
    "planter": ("give the pot a rolled rim", "add a pair of handles"),
    "ring": ("split the ring on one side", "add a snap groove in the seat"),
    "plate": ("chamfer all outside edges", "add a slot across the middle"),
}
_LABELS = {
    "shaft": {
        "diameter": ("shaft diameter", "shaft OD"),
        "length": ("overall shaft length", "length of the shaft"),
        "span": ("housing length", "axial length of the housing"),
        "shell": ("housing wall thickness", "wall of the housing"),
        "flange": ("flange thickness", "thickness of each flange"),
        "wall": ("bushing wall thickness", "wall of each bush"),
        "height": ("bushing insertion depth", "length of each bush inside the housing"),
    },
    "planter": {
        "diameter": ("body diameter before decoration", "outside diameter of the plain body"),
        "height": ("pot height", "height of the planter"),
        "wall": ("side wall thickness", "thickness of the sides"),
        "floor": ("floor thickness", "thickness of the base"),
        "ribs": ("spiral rib count", "number of ribs"),
        "drains": ("drain count", "number of drains"),
        "bore": ("drain hole diameter", "diameter of each drain"),
    },
    "ring": {
        "diameter": ("ring OD", "outside diameter of the ring"),
        "bore": ("ring bore", "ring inside diameter"),
        "height": ("shared height", "height of both pieces"),
        "wall": ("seat wall thickness", "wall thickness of the outer sleeve"),
    },
    "plate": {
        "length": ("length", "plate length"),
        "width": ("width", "plate width"),
        "thickness": ("thickness", "plate thickness"),
        "bore": ("hole diameter", "diameter of each hole"),
        "inset": (
            "inset of hole centres from both edges",
            "edge distance to hole centre on both axes",
        ),
        "diameter": ("pocket diameter", "diameter of the pocket"),
        "depth": ("pocket depth", "depth of the pocket"),
    },
}


def _drawing(family, style, slot):
    twin = family in _EXCHANGE
    n = (style * _COUNTS[family] + slot) // (2 if twin else 1)

    # Unique primary dimensions on a finer grid than the other measurements.
    def primary(start):
        return start + n % 17 + (n * 100 + 13) / 10_000

    a, b = (32 + n % 6) / 10, (43 + n % 10) / 10
    if twin and (n // 3 + slot) % 2:
        a, b = b, a
    values = dict(wall=a, clearance=(30 + n % 8 * 2) / 100, tolerance=(2 + n % 4) / 100)
    if family == "shaft":
        ops = ("shaft", "bushings", "housing") + (("spacer",) if n % 2 else ())
        values.update(
            diameter=primary(16),
            length=110 + n % 24,
            span=65 + n % 18,
            height=14 + n % 9,
            flange=(21 + n % 8) / 10,
            shell=b,
        )
    elif family == "planter":
        ops = ("planter",)
        if n % 4 >= 2:
            ops += ("spiral",)
        if style % 2:
            ops += ("drain",)
        if n % 2:
            ops += ("saucer",)
        values.update(
            diameter=primary(104),
            height=115 + n,
            floor=b,
            ribs=7 + n % 5,
            twist=(-1 if (style // 2 + style + n) % 2 else 1) * (65 + n),
            drains=3 + n % 4,
            bore=(42 + n % 13) / 10,
            clearance=(24 + n % 8) / 10,
        )
    elif family == "ring":
        ops = ("ring", "seat")
        values.update(diameter=primary(55), bore=29 + n % 10, height=13 + n % 8)
    else:
        ops = ("plate",)
        if slot & 1:
            ops += ("drill",)
        if slot & 2:
            ops += ("pocket",)
        values.update(
            length=primary(136),
            width=86 + n,
            thickness=12 + n % 6,
            bore=6 + n % 4,
            inset=12 + n % 7,
            diameter=31 + n % 9,
            depth=4 + n % 5,
        )
    return Program(ops, {k: values[k] for k in required(ops)})


def _clause(family, style, slot, field, value):
    group = slot // 2 if family in _EXCHANGE else slot
    variant = (style + group) % 2
    number = str(int(value)) if int(value) == value else str(value)
    quantity = number + ("" if field in {"ribs", "drains"} else " mm")
    if field == "clearance":
        radial = (style // 2 + group // 2) % 2 == 0
        amount = Decimal(str(value))
        if radial and family != "planter":
            amount /= 2
        if not radial and family == "planter":
            amount *= 2
        quantity = f"{amount} mm"
        label = ("radial" if radial else "diametral") + " clearance"
        label += {"shaft": " at both interfaces", "planter": " to the saucer", "ring": ""}[family]
    elif field == "tolerance":
        label = "tolerance per mating diameter"
        quantity = ("±" if variant else "+/- ") + quantity
    elif field == "twist":
        label = "twist from base to rim seen from above"
        direction = "clockwise" if value < 0 else "counterclockwise"
        quantity = f"{abs(int(value))} degrees {direction}"
    else:
        label = _LABELS[family][field][variant]
    return (
        f"{label} = {quantity}",
        f"{label}: {quantity}",
        f"{label} of {quantity}",
        f"{quantity} for {label}",
        f"{label} {quantity}",
        f"{label} should be {quantity}",
    )[style]


def _requests(family, style, slot):
    graph = _drawing(family, style, slot)
    head = [_INTRO[family][style], *(_OPTIONS[op] for op in graph.ops if op in _OPTIONS)]
    fields = list(graph.values)
    offset = (style + (slot // 2 if family in _EXCHANGE else slot)) % len(fields)
    order = fields[offset:] + fields[:offset]
    if style % 2:
        order.reverse()
    clauses = {k: _clause(family, style, slot, k, graph.values[k]) for k in order}
    sep = ("; ", "\n", ", ", "; ", " / ", ". ")[style]

    def render(skip=None, extra=None):
        items = [*head, *(line for k, line in clauses.items() if k != skip)]
        if extra:
            items.append(extra)
        return sep.join(items)

    index = style * _COUNTS[family] + slot
    issue = ("omission", "unsupported", "conflict")[index % 3]
    missing = extra = None
    if issue == "omission":
        # Use a stride coprime to every arity to exercise all 18 fields.
        missing = fields[(11 * (index // 3)) % len(fields)]
    elif issue == "unsupported":
        extra = _EXTRA[family][(index // 3) % 2]
    else:
        field = fields[(index // 3) % min(3, len(fields))]
        extra = _clause(family, style, slot, field, graph.values[field] + 1)
    return graph, render(), render(missing, extra), issue, missing


def _cases():
    for family, count in _COUNTS.items():
        for style in range(6):
            for slot in range(count):
                yield family, style, _requests(family, style, slot)


def records():
    rows = []
    for pair, (family, style, example) in enumerate(_cases()):
        graph, text, negative, issue, _ = example
        meta = dict(family=family, style=style, pair=pair)
        rows.append(dict(text=text, target=graph, issue="complete", **meta))
        rows.append(dict(text=negative, target=None, issue=issue, **meta))
    return rows


def omitted_fields():
    return {i: row[-1] for i, (_, _, row) in enumerate(_cases()) if row[-1] is not None}


def swaps():
    return [
        (i, i + 1)
        for i, (family, _, _) in enumerate(_cases())
        if family in _EXCHANGE and i % 2 == 0
    ]
