"""Paired synthetic assembly instructions with explicit quantity conventions.

After the unchanged Gen-67 prefix, each eight-row block has three fresh
drawings. Rows 0/1, 2/3 and 4/5 describe one drawing each in opposite orders.
Row 6 drops exactly one labelled quantity from row 0. Row 7 introduces a
contradiction into row 3. No new dimension is inferred for an incomplete row.
"""

from decimal import Decimal
from random import Random

from formacad.data import design_clauses as previous
from formacad.data import design_diverse, design_requests
from formacad.data.design_requests import Example
from formacad.data.design_schema import Program

TRAIN_SIZE = previous.TRAIN_SIZE + 80_000
_FAMILIES = ("plate", "ring", "ring", *("planter",) * 3, *("shaft",) * 4)


def _drawing(block, pair):
    cycle, slot = divmod(block, len(_FAMILIES))
    family = _FAMILIES[slot]
    family_block = cycle * _FAMILIES.count(family) + slot - _FAMILIES.index(family)
    rank = 3 * family_block + pair
    rng = Random(68_000_000 + 3 * block + pair)
    if family == "shaft":
        ops = ("shaft", "bushings", "housing") + (("spacer",) if rank % 2 else ())
        graph = design_diverse.shaft_dimensions(ops, rank, design_diverse.SHAFT_ANCHORS, rng)
        key = "length"
    else:
        variants = design_requests.VARIANTS[family]
        ops = variants[rank % len(variants)]
        graph = design_requests.dimensions(ops, rank, design_requests.TRAIN_ANCHORS[family], rng)
        key = "width" if family == "plate" else "diameter"
    # Preserve the anchor split and the held-out planter combination. The
    # secondary coordinate uses a .02 mm offset from the old tenths grid.
    value = (round(graph.values[key] * 100) + 2) / 100
    return Program(ops, {**graph.values, key: value})


_SUBJECTS = {
    "plate": (
        "a rectangular support plate", "a flat rectangular mounting plate",
        "a rectangular base plate", "a rectangular plate for my fixture",
    ),
    "ring": (
        "a ring nested in a concentric sleeve with both ends flush",
        "a ring inside a round seat at the same height",
        "a matching ring and outer collar with their faces flush",
        "a ring and a coaxial socket of equal axial length",
    ),
    "planter": (
        "a cylindrical plant pot", "a round straight sided planter",
        "a cylindrical flowerpot", "a planter with a cylindrical body",
    ),
    "shaft": (
        "a centred shaft with a tubular housing and two opposed bushes flanged outwards",
        "a shaft centered in a housing with flanged bushings at opposite ends, flanges outside",
        "a round housing, centered shaft and 2 matching bushes with outward facing flanges",
        "a shaft centered in a cylindrical housing with a bushing at each end, flanges out",
        "a housing and coaxial centered shaft with identical flanged bushes facing out",
    ),
}
_FEATURES = {
    "drill": ("a through hole at each corner", "four corner through holes"),
    "pocket": ("a round flat bottom pocket in the middle", "a central circular recess on top"),
    "spiral": ("raised spiral ribs around the outside", "a pattern of raised helical ridges"),
    "drain": ("a circular array of drain holes", "evenly spaced drainage holes in the bottom"),
    "saucer": ("a fitted saucer underneath", "a matching drip tray"),
    "spacer": (
        "a matching spacer tube between the bushings",
        "a matching sleeve spacer filling the gap",
        "a matching distance spacer between the two bushes",
    ),
}
_TERMS = {
    "plate": {
        "length": ("length along X", "plate length", "X dimension", "length of the base"),
        "width": ("width along Y", "plate width", "Y dimension", "breadth of the plate"),
        "thickness": ("thickness along Z", "plate gauge", "stock thickness", "plate thickness"),
        "bore": ("hole diameter", "corner drill diameter", "diameter of each through hole"),
        "inset": ("hole inset from both edges", "edge to centre distance", "hole centre offset"),
        "diameter": ("diameter of the recess", "central pocket diameter", "pocket OD"),
        "depth": ("depth of the recess", "depth of cut", "pocket depth"),
    },
    "ring": {
        "diameter": ("ring OD", "outside diameter of the ring", "outer diameter of the ring"),
        "bore": ("ring ID", "inside diameter of the ring", "bore of the inner ring"),
        "height": ("common height", "axial length of both parts", "shared height"),
        "wall": ("seat wall", "wall of the outer sleeve", "collar thickness", "housing wall"),
    },
    "planter": {
        "diameter": ("pot OD", "outside diameter of the body", "planter diameter", "body OD"),
        "height": ("total height", "height of the pot", "base to rim height", "body height"),
        "wall": ("side wall thickness", "sidewall", "wall of the pot", "thickness at the sides"),
        "floor": ("bottom thickness", "thickness of the base", "floor of the pot", "base gauge"),
        "ribs": ("rib count", "total number of ribs", "number of ridges"),
        "twist": ("total rib twist", "angle of rotation", "spiral sweep", "turn of each rib"),
        "drains": ("number of drainage holes", "drain count", "number of outlets"),
        "bore": ("drain hole diameter", "diameter of each drain", "outlet bore"),
    },
    "shaft": {
        "diameter": ("shaft OD", "shaft diameter", "diameter of the shaft", "rod diameter"),
        "length": ("shaft length", "length of the shaft", "shaft overall length", "rod length"),
        "height": ("bush barrel length", "length of each barrel", "bushing insertion depth",
                   "bushing length excluding the flange", "depth of each bush inside the housing"),
        "wall": ("bush wall thickness", "wall of each bushing", "radial bush wall",
                 "bushing barrel wall", "wall thickness of the bushes"),
        "flange": ("flange thickness", "thickness of each flange", "axial flange thickness",
                   "flange gauge", "thickness at the flange"),
        "span": ("housing length", "housing span", "length of the housing",
                 "distance between housing faces", "housing axial length"),
        "shell": ("housing wall thickness", "wall of the housing", "housing shell",
                  "housing radial wall", "thickness of the housing wall"),
    },
}
_TOLERANCES = (
    "tolerance per mating diameter", "tolerance on each fit diameter",
    "tol per mating diameter", "tolerance on every mating diameter",
)
_GAPS = {
    "radial": ("radial clearance", "gap per side", "clearance each side", "radial gap"),
    "diametral": ("diametral clearance", "gap on diameter", "diametral gap", "diametral play"),
}
_SCOPE = {
    "shaft": (" at both fits", " at each interface", " for both fits"),
    "ring": (" at the fit", " between ring and seat", ""),
    "planter": (" in the tray", " at the saucer", " between pot and saucer"),
}


def _quantity(field, value, family, basis, direction, rng):
    if field in {"drains", "ribs"}:
        return str(int(value))
    if field == "twist":
        angle = f"{abs(value):g}" if direction else f"{value:+g}"
        return angle + rng.choice(("°", " deg", " degrees"))
    number = Decimal(str(value))
    if field == "clearance":
        if family == "planter" and basis == "diametral":
            number *= 2
        if family != "planter" and basis == "radial":
            number /= 2
    unit = "mm"
    if rng.random() < 0.25:
        number /= 10
        unit = "cm"
    prefix = rng.choice(("±", "+/- ", "+/-", "")) if field == "tolerance" else ""
    return prefix + format(number.normalize(), "f") + rng.choice((" ", " ", "")) + unit


def _label(field, family, basis, rng):
    if field == "clearance":
        return rng.choice(_GAPS[basis]) + rng.choice(_SCOPE[family])
    if field == "tolerance":
        return rng.choice(_TOLERANCES)
    return rng.choice(_TERMS[family][field])


def _wording(label, quantity, second, spoken, rng):
    if second:
        forms = (
            "use {q} for {label}", "allow {q} for {label}",
            "{q} for the {label}", "I need {q} for {label}",
        ) if spoken else ("{q} {label}", "{q} for {label}", "{q} ({label})")
    else:
        forms = (
            "set {label} to {q}", "keep {label} at {q}", "{label} should be {q}",
            "make the {label} {q}",
        ) if spoken else ("{label}: {q}", "{label} = {q}", "{label} {q}")
    return rng.choice(forms).format(q=quantity, label=label)


def _describe(graph, index, second, issue):
    family = graph.ops[0]
    rng = Random(68_100_000 + index)
    subject = rng.choice(_SUBJECTS[family])
    fields = list(graph.values)
    rng.shuffle(fields)
    if second:
        fields.reverse()
    # Give one version in each measurement convention. Occasionally use a
    # signed angle in one of the versions instead of explicit handedness.
    basis = None
    if "clearance" in fields:
        basis = "radial" if bool(rng.getrandbits(1)) != second else "diametral"
    direction = None
    if "twist" in fields and rng.randrange(3) != int(second):
        direction = "clockwise" if graph.values["twist"] < 0 else "counterclockwise"
    spoken = bool(rng.getrandbits(1)) != second
    rng = Random(68_200_000 + 2 * index + second)
    changed = rng.choice(fields)
    if issue == "conflict":
        if direction:
            changed = "twist"
        elif basis and index % 13 < 9:
            changed = "clearance"

    parts = []
    for op in graph.ops:
        if op in _FEATURES:
            prefix = rng.choice(("include ", "add ", "give it ", "I also want "))
            parts.append((prefix + rng.choice(_FEATURES[op]), ()))

    for field in fields:
        value = graph.values[field]
        label = _label(field, family, basis, rng)
        q = _quantity(field, value, family, basis, direction, rng)
        phrase = _wording(label, q, second, spoken, rng)
        if field == "twist" and direction:
            word = direction
            if direction == "counterclockwise" and rng.getrandbits(1):
                word = "counter-clockwise"
            phrase += f" {word} " + rng.choice((
                "from bottom to top viewed from above", "as seen from above going up",
                "looking down from above as the ribs rise",
            ))
        parts.append((phrase, (field,)))
    rng.shuffle(parts)
    opening = rng.choice(("Could you model ", "Please design ", "Draw ", "Make me ", "I need "))
    intro = opening + subject
    intro_roles = ("ignore",) if "2" in subject else ()
    parts.insert(0 if rng.random() < 0.75 else rng.randrange(len(parts) + 1), (intro, intro_roles))
    sep = rng.choice((". ", ", ", "; ")) if spoken else rng.choice(("\n", " | ", "; ", ", "))
    if issue == "missing":
        parts = [part for part in parts if part[1] != (changed,)]
    elif issue == "conflict":
        if changed == "twist" and direction:
            opposite = "clockwise" if direction == "counterclockwise" else "counterclockwise"
            parts.append((f"the same twist must also be {opposite} as seen from above", ()))
        elif changed == "clearance":
            opposite = "radial" if basis == "diametral" else "diametral"
            parts.append((f"the {opposite} clearance must equal the {basis} clearance", ()))
        else:
            value = round(graph.values[changed] + 1, 2)
            q = _quantity(changed, value, family, basis, direction, rng)
            parts.append((f"{_label(changed, family, basis, rng)} = {q}", (changed,)))

    text = sep.join(phrase for phrase, _ in parts)
    roles = tuple(role for _, group in parts for role in group)
    if issue:
        item = Example(text, None, ("ignore",) * len(roles))
        return item, changed if issue == "missing" else None, None, None
    return Example(text, graph, roles), None, direction, basis


def annotated(i: int) -> tuple[Example, str | None, str | None, str | None]:
    """Return row, omitted field, unsigned angle convention and stated gap basis."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    if i < previous.TRAIN_SIZE:
        return previous.example(i), None, None, None
    block, slot = divmod(i - previous.TRAIN_SIZE, 8)
    pair = slot // 2 if slot < 6 else slot - 6
    issue = {6: "missing", 7: "conflict"}.get(slot)
    return _describe(_drawing(block, pair), 3 * block + pair, bool(slot % 2), issue)


def example(i: int) -> Example:
    return annotated(i)[0]
