"""Indexed pairs of supported instructions and requests needing clarification.

The second row changes a feature, adds unsupported geometry, gives competing
measurements or removes a quantity. A supported row can mention several
measurements in the same sentence. Placeholders record their reading order.
"""

from random import Random
from string import Formatter

from formacad.data import design_bindings, design_diverse, design_requests
from formacad.data import design_relations as previous
from formacad.data.design_requests import Example
from formacad.data.design_schema import Program

TRAIN_SIZE = previous.TRAIN_SIZE + 80_000
_FAMILIES = ("shaft",) * 5 + ("planter",) * 3 + ("plate", "ring")
_ISSUES = ("unsupported", "conflict", "unsupported", "omission", "unsupported")

_SUBJECTS = {
    "shaft": (
        "Run a shaft through a tubular housing with equal projections and identical "
        "flanged bushes facing out at the ends",
        "Centre the shaft in a round housing with a matching bushing at either end "
        "and both flanges on the outside",
        "Use a cylindrical housing around a centered shaft and a pair of opposed "
        "bushings with the flanges pointing out",
        "I need a shaft centered in a housing with equal end bushes flanged outwards",
        "Fit a bush from each end of the housing with the flanges outside and "
        "center the shaft between the ends",
    ),
    "planter": (
        "Make me an open cylindrical planter",
        "I'd like a round flowerpot with straight sides",
        "Please draw a cylindrical plant pot with an open top",
        "I want a planter with a round base and vertical walls",
    ),
    "plate": ("Draw a flat rectangular base plate", "I want a rectangular mounting plate"),
    "ring": (
        "Fit a ring inside a matching cylindrical seat with both faces flush",
        "I need a ring and a concentric sleeve of equal height",
    ),
}

# A reference to the housing can describe where a bushing sits rather than
# which part owns the measurement. Mix adjacent and separate specifications.
_GROUPS = {
    "shaft": {
        ("diameter", "length"): (
            "the shaft is {diameter} in diameter and {length} long",
            "use a {length} long shaft with an OD of {diameter}",
            "for the shaft allow {diameter} OD and {length} end to end",
        ),
        ("span", "shell"): (
            "the housing is {span} long with a wall of {shell}",
            "make the housing wall {shell} thick and its overall length {span}",
            "for the housing use {span} between the end faces and {shell} for the wall",
            "give the tube a {shell} radial wall and a length of {span}",
        ),
        ("wall", "height"): (
            "each bush extends {height} inside the housing and has a {wall} wall",
            "use a {wall} wall on each bush and insert it {height} into the housing",
            "each bushing goes {height} into the tube with a barrel wall of {wall}",
            "give each bush a wall of {wall} and an insertion depth of {height}",
            "allow {height} for the part of each bush in the housing and {wall} for its wall",
        ),
    },
    "planter": {
        ("diameter", "height"): (
            "the pot is {height} tall and {diameter} across the outside",
            "use {diameter} for the body OD and {height} from the base to the rim",
        ),
        ("wall", "floor"): (
            "leave {floor} in the bottom and {wall} along the sides",
            "make the side wall {wall} thick and the base {floor} thick",
            "use {floor} for the bottom wall and {wall} for the vertical wall",
            "give it {wall} sides with a {floor} floor",
        ),
    },
    "plate": {
        ("width", "length"): (
            "the blank is {length} long and {width} wide",
            "use {width} along Y and {length} along X",
        ),
    },
    "ring": {
        ("diameter", "bore"): (
            "the ring measures {diameter} outside and {bore} inside",
            "use a ring with a {bore} bore and a {diameter} OD",
        ),
    },
}
_SINGLE = {
    ("shaft", "height"): (
        "each bush reaches {height} into the housing",
        "the length of each bushing inside the housing is {height}",
        "the part of each bush inserted in the tube is {height} long",
        "allow {height} for the barrel inside each end of the housing",
        "the insertion length per bush is {height} excluding the flange",
        "each bushing fits {height} deep in the housing",
    ),
    ("shaft", "span"): (
        "the housing measures {span} from end to end",
        "make the housing itself {span} long",
        "the length of the housing alone is {span}",
        "space the housing faces {span} apart",
    ),
    ("shaft", "flange"): (
        "each flange is {flange} thick outside the housing",
        "leave {flange} for the axial thickness of each flange",
        "the flanges are {flange} thick",
    ),
    ("planter", "wall"): (
        "keep {wall} of material around the sides",
        "the upright wall should be {wall} thick",
        "use {wall} for the wall above the floor",
    ),
    ("planter", "floor"): (
        "keep {floor} under the pot cavity",
        "leave a {floor} thick base",
        "the bottom wall should be {floor} thick",
    ),
}

# Keep the measurements and operation vocabulary while moving the requested
# feature to an unsupported surface or changing the number of components.
_REPLACEMENT = {
    "spacer": (
        "a pair of equal sleeve spacers filling the space between the bushes",
        "a matching spacer on each end outside the flanges",
        "a split spacer sleeve between the bushes",
    ),
    "spiral": (
        "raised spiral ribs on the inside wall",
        "a pattern of helical ridges inside the pot",
        "spiral ribs on both the inside and the outside",
    ),
    "saucer": (
        "a fitted square saucer underneath",
        "a matching tray with a hole in the middle",
        "a pair of identical drip trays",
    ),
    "drain": (
        "a ring of drain holes through the side wall",
        "evenly spaced drainage holes around the rim",
        "a straight row of drain holes across the bottom",
    ),
    "drill": (
        "a through hole in the middle of each edge",
        "a pair of through holes at each corner",
        "corner holes through the sides of the plate",
    ),
    "pocket": (
        "a circular pocket at each end",
        "a central recess on the underside",
        "a pocket in both faces at the center",
    ),
}
_EXTRA = {
    "shaft": (
        "a third bush in the middle of the housing",
        "a ring on each end of the shaft",
        "a through hole across the shaft",
        "a matching second housing on the same shaft",
        "a circular pocket in the end of the shaft",
        "a flat mounting plate below the housing",
        "a bore down the length of the shaft",
        "a hole in the side of each bush",
        "a pair of extra flanges on the housing itself",
        "a second shaft parallel to the first",
    ),
    "planter": (
        "a ring around the top of the pot",
        "a second wall inside the first one",
        "a matching cover over the opening",
        "a through hole halfway up the side",
        "a circular recess in the floor",
        "a raised base on the outside",
        "a smaller pot inside the larger one",
        "a flat side on the outside",
    ),
    "plate": (
        "a through hole in the middle",
        "a second plate standing on the first",
        "a circular ring on the top face",
        "a raised wall around the plate",
        "a pair of pockets on the bottom",
        "a through bore along the length of the plate",
    ),
    "ring": (
        "a second ring above the first",
        "a flange around the seat",
        "a bore through the side of the sleeve",
        "a second sleeve around the outside",
        "a raised wall along the top of the ring",
        "a flat circular plate below the ring",
        "a set of through holes in the seat",
        "a pocket in the outside of the ring",
    ),
}


def _drawing(index, rng):
    cycle, slot = divmod(index, len(_FAMILIES))
    family = _FAMILIES[slot]
    rank = cycle * _FAMILIES.count(family) + slot - _FAMILIES.index(family)
    if family == "shaft":
        ops = ("shaft", "bushings", "housing") + (("spacer",) if rank % 2 else ())
        graph = design_diverse.shaft_dimensions(ops, rank, design_diverse.SHAFT_ANCHORS, rng)
        key = "length"
    else:
        variants = design_requests.VARIANTS[family]
        ops = variants[rank % len(variants)]
        graph = design_requests.dimensions(ops, rank, design_requests.TRAIN_ANCHORS[family], rng)
        key = "width" if family == "plate" else "diameter"
    # Preserve the anchor split, but place secondary dimensions on a new
    # grid, six hundredths above the tenths used by the base generators.
    values = dict(graph.values)
    values[key] = (round(values[key] * 100) + 6) / 100
    if family == "shaft":
        values["wall"], values["shell"] = (x / 10 for x in rng.sample(range(38, 76), 2))
    if family == "planter":
        values["wall"] = rng.randint(25, 80) / 10
    return Program(ops, values)


def _clauses(graph, basis, direction, changed, rng):
    family = graph.ops[0]
    groups = []
    remaining = list(graph.values)
    for fields, forms in _GROUPS[family].items():
        # Leave one standalone measurement to support a one-clause omission.
        if changed not in fields and rng.randrange(4):
            groups.append((None, rng.choice(forms)))
            for key in fields:
                remaining.remove(key)
    for key in remaining:
        if (family, key) in _SINGLE and rng.randrange(4):
            phrase = rng.choice(_SINGLE[family, key])
        else:
            label = previous._label(key, family, basis, rng)
            form = rng.choice(("{l} {q}", "{q} for the {l}", "{l} is {q}", "use {q} for {l}"))
            phrase = form.format(l=label, q="{" + key + "}")
            if key == "twist":
                phrase += f" {direction} from bottom to top as seen from above"
        groups.append((key, phrase))
    for op in graph.ops:
        if op in _REPLACEMENT:
            groups.append((op, rng.choice(design_bindings._FEATURES[op])))
    rng.shuffle(groups)
    return groups


def _describe(index, negative):
    rng = Random(70_000_000 + index)
    graph = _drawing(index, rng)
    family = graph.ops[0]
    subject = rng.choice(_SUBJECTS[family])
    basis = rng.choice(("radial", "diametral")) if "clearance" in graph.values else None
    direction = None
    if "twist" in graph.values:
        direction = "clockwise" if graph.values["twist"] < 0 else "counterclockwise"
    amounts = {
        key: design_bindings._quantity(key, value, family, basis, direction, rng)
        for key, value in graph.values.items()
    }
    changed = rng.choice(list(amounts))
    groups = _clauses(graph, basis, direction, changed, rng)
    prefix = rng.choice(("add ", "include ", "I need ", "give it ", "use "))
    separator = rng.choice((", ", ". ", "\n"))
    # Advance the issue offset by one each cycle of families. Five cycles
    # cover every issue for every slot and both shaft configurations.
    issue = _ISSUES[(index + index // len(_FAMILIES)) % len(_ISSUES)] if negative else None
    missing = None
    if issue == "omission":
        groups = [part for part in groups if part[0] != changed]
        missing = changed
    elif issue == "conflict":
        value = graph.values[changed]
        other = round(value + (1 if value > 0 else -1), 2)
        alternate = design_bindings._quantity(changed, other, family, basis, direction, rng)
        if rng.randrange(2):
            amounts[changed] += " or " + alternate
        else:
            label = previous._label(changed, family, basis, rng)
            phrase = f"{label} must also be {alternate}"
            if changed == "twist":
                phrase += f" {direction} from bottom to top as seen from above"
            groups.insert(rng.randrange(len(groups) + 1), (changed, phrase))
    elif issue == "unsupported":
        features = [i for i, (op, _) in enumerate(groups) if op in _REPLACEMENT]
        if features and rng.randrange(2):
            i = rng.choice(features)
            op = groups[i][0]
            groups[i] = (op, rng.choice(_REPLACEMENT[op]))
        else:
            groups.insert(rng.randrange(len(groups) + 1), ("extra", rng.choice(_EXTRA[family])))
    clauses = [
        prefix + phrase if key in _REPLACEMENT or key == "extra" else phrase
        for key, phrase in groups
    ]
    body = separator.join(clauses)
    text = subject + ". " + body.format(**amounts) + "."
    if issue:
        count = len(amounts) + (issue == "conflict") - (issue == "omission")
        return Example(text, None, ("ignore",) * count), missing, None, None, issue
    roles = tuple(key for _, key, _, _ in Formatter().parse(body) if key)
    return Example(text, graph, roles), None, direction, basis, "complete"


def annotated(i: int) -> tuple[Example, str | None, str | None, str | None, str | None]:
    """Return row, omitted field, angle, clearance convention and known request class."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    if i < previous.TRAIN_SIZE:
        return previous.annotated(i)
    index, negative = divmod(i - previous.TRAIN_SIZE, 2)
    return _describe(index, negative)


def example(i: int) -> Example:
    return annotated(i)[0]
