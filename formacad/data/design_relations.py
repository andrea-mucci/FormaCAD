"""Component-labelled dimension swaps for the indexed synthetic text release.

Each block adds two pairs of different drawings, one other complete request
and three minimally changed negatives. In each pair the numeric stream,
including units and order, is identical. Exchanging only the component
labels must exchange the two dimensions in the editable program.
"""

from random import Random

from formacad.data import design_bindings as previous
from formacad.data import design_clauses, design_diverse, design_requests
from formacad.data.design_requests import Example
from formacad.data.design_schema import Program


TRAIN_SIZE = previous.TRAIN_SIZE + 80_000
_ISSUES = ("omission", "conflict", "unsupported")
_SUBJECTS = {
    "shaft": (
        "Centre a shaft through a tubular housing with identical bushes flanged out",
        "Fit a centered shaft in a bored housing with matching outward flanged bushings",
        "Shaft centred in a tube with opposed bushes and external flanges",
        "Center the shaft in a round housing with a bush at either end flanges outside",
        "Cylindrical housing with equal shaft projections and two bushings flanged outside",
        "A centered shaft through a housing with identical flanged bushes facing out",
        "Use opposed flanged bushes facing out around a centred shaft inside a housing",
    ),
    "planter": (
        "Lay out a round planter with vertical sides",
        "Cylindrical flower pot open at the top",
        "Start with a straight sided cylindrical planter",
        "Draw a round plant pot with upright sides",
    ),
    "plate": ("Start with a flat rectangular blank for a plate", "Lay out a rectangular plate"),
    "ring": ("Fit a ring flush inside an annular seat", "Put a ring in a sleeve with flush ends"),
}
_SHAFT_TERMS = {
    "diameter": ("shaft OD", "outside diameter of the shaft", "diameter of shaft", "shaft Ø"),
    "length": (
        "length of the shaft", "end to end shaft length", "overall length of shaft",
        "shaft length overall", "axial length of shaft",
    ),
    "height": (
        "bushing insertion depth", "length of each barrel alone", "bush penetration depth",
        "axial length of each barrel", "barrel length without flange",
        "length of bushing excluding flange", "bush insertion depth",
    ),
    "span": (
        "axial span of housing", "housing length", "overall length of the housing",
        "length across housing faces", "length of the tube", "housing body length",
    ),
    "wall": (
        "thickness of each bush wall", "wall of each bushing", "radial bushing wall thickness",
        "barrel wall", "radial thickness of the bushes", "wall thickness of each bushing",
        "bushing wall", "wall of the bush barrel", "bush radial thickness",
    ),
    "shell": (
        "thickness of the housing wall", "radial thickness of housing shell", "tube wall",
        "housing wall", "wall thickness of the housing", "housing shell thickness",
        "wall of the housing", "radial housing thickness", "housing tube wall",
    ),
    "flange": (
        "axial thickness of each flange", "bushing flange thickness",
        "thickness of the flanges", "thickness of each flange",
    ),
}
_POT_TERMS = {
    "floor": (
        "pot floor", "bottom wall thickness", "thickness across the base",
        "thickness of the bottom", "base thickness", "thickness of pot floor",
    ),
    "wall": (
        "side wall", "pot wall thickness", "thickness of the sides",
        "wall thickness at the sides", "sidewalls", "thickness of pot wall",
    ),
}
_FITS = (
    "Match both fit allowances",
    "Both fits share the clearance and tolerance",
    "Apply the fits at both interfaces",
    "Same fits from shaft to bushes and bushes to housing",
)
_SPACERS = (
    "a sleeve spacer spanning the barrels with their ID and OD",
    "a matching spacer between the inner bush ends",
    "a spacer matching barrel bore and outside diameter between bushes",
    "a central spacer sleeve filling the gap between the bushes",
)
_UNSUPPORTED = {
    "shaft": (
        "a grease port in the housing", "a retaining groove along the barrel",
        "a stepped shoulder on the shaft", "threads on the shaft ends",
        "a keyway down the shaft", "a threaded end", "a support pedestal under the housing",
        "cooling fins on the tube", "a cross hole in the shaft", "a key slot",
    ),
    "planter": (
        "a rolled lip on the rim", "a pouring spout", "a side handle", "two handles",
        "a tapered body", "short feet", "an embossed figure", "a removable divider",
    ),
    "plate": (
        "a slot through the middle", "rounded corners", "a raised edge",
        "a bevel underneath", "a triangular notch", "a thread in the sides",
    ),
    "ring": (
        "a split along the ring", "a keyway in the ring", "an internal groove",
        "a knurled outside surface", "a hexagonal outside", "a mounting foot",
    ),
}


def _drawing(block, group, rng):
    """Keep the original anchor exclusions and held-out planter combination."""
    if group == 0 or (group == 1 and block % 2 == 0):
        rank = block if group == 0 else 10_000 + block // 2
        ops = ("shaft", "bushings", "housing") + (("spacer",) if rank % 2 else ())
        graph = design_diverse.shaft_dimensions(ops, rank, design_diverse.SHAFT_ANCHORS, rng)
        # The flange overhang check must hold in both orientations. Even
        # the smaller wall supports more than half of the larger one.
        wall, shell = rng.sample(range(38, 76), 2)
        return Program(ops, {
            **graph.values, "wall": wall / 10, "shell": shell / 10,
            "length": (round(graph.values["length"] * 100) + 4) / 100,
        })
    rank = block // 2
    family = "planter" if group == 1 else ("plate" if block % 2 else "ring")
    variants = design_requests.VARIANTS[family]
    ops = variants[rank % len(variants)]
    anchors = design_requests.TRAIN_ANCHORS[family]
    graph = design_requests.dimensions(ops, rank, anchors, rng)
    values = dict(graph.values)
    if family == "planter":
        # Either dimension can become the floor. Use a distinct diameter per
        # pair, off all earlier grids (tenths, +0.05 and +0.02 mm).
        values["floor"], values["wall"] = (x / 10 for x in rng.sample(anchors, 2))
        values["diameter"] = (70_004 + 10 * ((rank * 7919) % 7000)) / 1000
    else:
        key = "width" if family == "plate" else "diameter"
        values[key] = (round(values[key] * 100) + 4) / 100
    return Program(ops, values)


def _label(field, family, basis, rng):
    if field == "tolerance":
        return rng.choice((
            "tolerance on each mating diameter", "individual fit diameter tolerance",
            "tolerance per mating diameter", "tolerance for each fitted diameter",
        ))
    if family == "shaft" and field in _SHAFT_TERMS:
        return rng.choice(_SHAFT_TERMS[field])
    if family == "planter" and field in _POT_TERMS:
        return rng.choice(_POT_TERMS[field])
    return previous._label(field, family, basis, rng)


def _conflict(graph, direction, basis, labels, rng):
    if direction:
        opposite = "clockwise" if direction == "counterclockwise" else "counterclockwise"
        return f"That twist must also be {opposite} from above", ()
    if basis and rng.randrange(2):
        return "Use equal radial and diametral gaps", ()
    key = rng.choice(list(graph.values))
    value = round(graph.values[key] + 1, 3)
    quantity = previous._quantity(key, value, graph.ops[0], basis, direction, rng)
    return f"{labels[key]} must also be {quantity}", (key,)


def _describe(block, group, swap, issue):
    rng = Random(69_000_000 + 3 * block + group)
    graph = _drawing(block, group, rng)
    family = graph.ops[0]
    basis = rng.choice(("radial", "diametral")) if "clearance" in graph.values else None
    direction = None
    if "twist" in graph.values:
        direction = "clockwise" if graph.values["twist"] < 0 else "counterclockwise"
    labels = {key: _label(key, family, basis, rng) for key in graph.values}
    keys = list(graph.values)
    rng.shuffle(keys)
    # Quantity literals are attached to positions. Only the labels move.
    amounts = [
        previous._quantity(k, graph.values[k], family, basis, direction, rng) for k in keys
    ]
    if swap:
        other = "shell" if family == "shaft" else "floor"
        a, b = keys.index("wall"), keys.index(other)
        keys[a], keys[b] = keys[b], keys[a]
        graph = Program(graph.ops, {
            **graph.values, "wall": graph.values[other], other: graph.values["wall"],
        })
    intro = rng.choice(_SUBJECTS[family])
    notes = []
    add_fit = family == "shaft" and rng.randrange(2)
    if add_fit:
        notes.append(rng.choice(_FITS))
    for op in graph.ops:
        if op in previous._FEATURES:
            feature = rng.choice(_SPACERS if op == "spacer" else previous._FEATURES[op])
            notes.append(rng.choice(("Add ", "Include ", "Fit ")) + feature)
    # Group short drawing notes and mix value-first and label-first clauses.
    # Choose the phrasing before removing a clause so its neighbours stay fixed.
    pattern = rng.choice(("{l} {q}", "{q} for {l}", "{l} = {q}", None, None))
    clauses = []
    for field, amount in zip(keys, amounts, strict=True):
        form = pattern or rng.choice((
            "{q} {l}", "{l} {q}", "{q} for the {l}", "set {l} to {q}", "{l} is {q}",
        ))
        phrase = form.format(l=labels[field], q=amount)
        if field == "twist":
            phrase += f" {direction} looking down as the ribs rise"
        clauses.append((phrase, (field,)))
    sep = rng.choice((". ", ", ", " and ", "; ", "\n"))
    intro += rng.choice((". ", ". Drawing notes — ", ". Details. ", ". My sizes. "))
    notes_first = rng.randrange(2)
    changed = rng.randrange(len(clauses))
    omitted = None
    if issue == "omission":
        omitted = keys[changed]
        del clauses[changed]
    elif issue == "unsupported":
        feature = rng.choice(_UNSUPPORTED[family])
        notes.insert(rng.randrange(len(notes) + 1), rng.choice(("Add ", "Include ", "Fit ")) + feature)
    elif issue == "conflict":
        clauses.insert(changed, _conflict(graph, direction, basis, labels, rng))
    details = sep.join(phrase for phrase, _ in clauses)
    notes.insert(len(notes) if notes_first else 0, details)
    text = intro + ". ".join(notes) + "."
    roles = tuple(role for _, fields in clauses for role in fields)
    if issue:
        return Example(text, None, ("ignore",) * len(roles)), omitted, None, None, issue
    return Example(text, graph, roles), None, direction, basis, "complete"


def annotated(i: int) -> tuple[Example, str | None, str | None, str | None, str | None]:
    """Return row, omitted field, angle, clearance convention and known request class."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    if i < previous.TRAIN_SIZE:
        fields = previous.annotated(i)
        issue = "complete" if fields[0].target else None
        if not issue and i >= design_clauses.TRAIN_SIZE:
            issue = "omission" if fields[1] else "conflict"
        return *fields, issue
    block, slot = divmod(i - previous.TRAIN_SIZE, 8)
    if slot < 5:
        return _describe(block, slot // 2, bool(slot % 2), None)
    # Rotate the three issues over the three drawing groups independently of
    # the alternating family and spacer cycles.
    group = (slot - 5 + block) % 3
    return _describe(block, group, group < 2 and bool((block // 3) % 2), _ISSUES[slot - 5])


def example(i: int) -> Example:
    return annotated(i)[0]
