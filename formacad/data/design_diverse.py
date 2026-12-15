"""Indexed synthetic text for Gen66. The first 60k requests are unchanged.

Rows 60k–90k use fresh dimensions for the original three families. Rows 90k–120k
are shaft assemblies. The same label can occur before or after a measurement.
Each phrase carries its numeric roles so reordering never changes the graph.
"""

from random import Random

from formacad.data import design_requests as source
from formacad.data import design_variation
from formacad.data.design_requests import Example
from formacad.data.design_schema import Program


SHAFT_START = source.TRAIN_SIZE + 30_000
TRAIN_SIZE = SHAFT_START + 30_000
SHAFT_ANCHORS = tuple(d for d in range(120, 361) if d % 7 != 3)
_SHAFT = ("shaft", "bushings", "housing")
_ISSUES = ("missing", "ambiguous", "conflict", "invalid", "unsupported")


def shaft_dimensions(ops: tuple[str, ...], rank: int, anchors: tuple[int, ...], rng: Random) -> Program:
    """Permute shaft OD and overall length pairs in tenths of a millimetre."""
    capacity = len(anchors) * 601
    if not 0 <= rank < capacity:
        raise ValueError("dimension pool exhausted")
    row, col = divmod((rank * 7919 + 173) % capacity, len(anchors))
    return Program(ops, dict(
        diameter=anchors[col] / 10,
        length=(1100 + row) / 10,
        wall=rng.randint(30, 60) / 10,
        height=rng.randint(100, 180) / 10,
        flange=rng.randint(20, 50) / 10,
        clearance=rng.randint(30, 100) / 100,
        tolerance=rng.randint(2, 10) / 100,
        span=rng.randint(480, 840) / 10,
        shell=rng.randint(50, 100) / 10,
    ))


def _scenario(i: int, rng: Random):
    if i < SHAFT_START:
        row, slot = divmod(i - source.TRAIN_SIZE, 4)
        family = ("plate", "ring", "plate", "planter")[slot]
        rank = row * 2 + slot // 2 if family == "plate" else row
        variants = source.VARIANTS[family]
        ops = variants[rank % len(variants)]
        anchors = source.TRAIN_ANCHORS[family]
        dimension_rank = source.TRAIN_SIZE // 3 + rank
        # The original planter grid has only 701 diameter choices per floor.
        # Continue on the interleaved half-step grid (70.05 to 139.95 mm),
        # retaining the floor split and keeping every base pair unique.
        if family == "planter" and dimension_rank >= 701 * len(anchors):
            offset = dimension_rank - 701 * len(anchors)
            base = source.dimensions(ops, offset, anchors, rng)
            row = ((offset * 7919 + 173) // len(anchors)) % 700
            program = Program(ops, {**base.values, "diameter": (7005 + 10 * row) / 100})
        else:
            program = source.dimensions(ops, dimension_rank, anchors, rng)
    else:
        rank = i - SHAFT_START
        ops = (*_SHAFT, "spacer") if rank % 2 else _SHAFT
        program = shaft_dimensions(ops, rank, SHAFT_ANCHORS, rng)

    # Every family has 20 complete and 5 clarification cases per 25 examples.
    # This period is coprime to every family’s number of variants.
    slot = (7 * rank + 11) % 25
    return program, _ISSUES[slot] if slot < len(_ISSUES) else None


_SUBJECTS = {
    "plate": (
        "a rectangular mounting plate", "a flat baseplate", "a plate for my jig",
        "a rectangular plate blank", "a simple flat plate", "a small rectangular panel",
        "a rectangular backplate", "a plate for a bracket", "a flat mounting pad",
    ),
    "ring": (
        "a ring sitting flush in a concentric sleeve",
        "a ring inside a round seat, both the same height",
        "a ring and its coaxial housing, flush at either end",
        "a ring and a matching seat of equal axial length",
        "a ring in a sleeve with both faces flush",
        "a ring nested in a seat of the same height",
    ),
    "planter": (
        "a cylindrical planter", "a round flower pot", "a straight sided plant pot",
        "a cylindrical pot for herbs", "a round desktop planter", "a simple round flowerpot",
        "a round pot for a succulent", "a cylindrical plant container",
    ),
    "shaft": (
        "a centered shaft in a round housing with two opposed flanged bushings, flanges out",
        "a shaft centered in a bored housing with 2 identical bushes, flanges outside",
        "a cylindrical housing with a centered shaft and a flanged bushing at each end, flanges out",
        "a centred shaft through a tubular housing with a pair of opposed externally flanged bushes",
        "a shaft centered in a cylindrical housing, 1 bushing per end, both flanges outside",
        "a centered shaft through a round housing with matching end bushings, flanges facing out",
    ),
}

_FEATURES = {
    "drill": (
        "a through hole in each corner", "a set of 4 corner holes",
        "four through bores at the corners", "corner bolt holes all the way through",
        "4 through holes at the corners", "a mounting hole through every corner",
        "a through hole pattern, 1 per corner", "a hole in each corner all the way through",
    ),
    "pocket": (
        "a circular recess in the middle", "a central blind round pocket",
        "a round pocket centered on the top face", "a shallow circular depression at the centre",
        "a flat bottomed round recess in the center", "a circular pocket dead center",
    ),
    "spiral": (
        "a raised helix pattern", "spiral ridges down the outside", "helical ribs",
        "a twisted rib pattern on the sides", "raised spiral fluting", "a spiral relief",
    ),
    "drain": (
        "a circle of drainage holes", "a ring of holes through the bottom",
        "evenly spaced drain holes in the base", "holes in the floor for drainage",
        "a circular pattern of drains", "weep holes around the base",
    ),
    "saucer": (
        "a saucer to catch the water", "a drip pan underneath", "a matching drip tray",
        "a fitted round tray", "a catch dish for the pot", "a separate saucer",
    ),
    "spacer": (
        "a matching sleeve spacer between the bushings",
        "a center spacer sleeve matching the bush ID and OD",
        "a matching tubular spacer filling the gap between the bushes",
        "a central spacer with the same bore and OD as the bushings",
        "a matching distance sleeve between the inner ends",
        "a matching spacer tube between the bushes",
    ),
}

_EXTRAS = (
    "add a keyway", "put a chamfer on every edge", "include a dovetail slot",
    "engrave a serial number", "give it a hexagonal opening", "add mounting tabs",
    "include a threaded insert", "emboss my initials", "add a hinge",
    "put a handle on it", "cut a square notch", "fillet all the corners",
    "add a countersink", "make a cable slot", "cut a thread on the outside",
)

# Nouns need to identify the part as well as the quantity. In particular the
# shaft, bushings and housing each have an independent axial dimension.
_NAMES = {
    "plate": {
        "length": ("length", "overall length", "plate length", "length of the plate", "L"),
        "width": ("width", "overall width", "plate width", "width of the plate", "W"),
        "thickness": ("thickness", "plate thickness", "stock thickness", "gauge", "T"),
        "bore": ("hole dia", "corner bore", "hole diameter", "bolt hole size", "through hole Ø"),
        "inset": ("inset", "edge distance", "hole offset", "edge to center", "hole centre inset"),
        "diameter": ("pocket diameter", "recess dia", "pocket Ø", "recess diameter", "pocket size"),
        "depth": ("depth", "depth of cut", "recess depth", "pocket depth", "depth of the recess"),
    },
    "ring": {
        "diameter": ("ring OD", "outside diameter of the ring", "ring outer dia", "ring outside Ø"),
        "bore": ("ring ID", "inside diameter of the ring", "ring bore", "ring inner dia"),
        "height": ("common height", "axial height", "height", "ring height", "shared axial length"),
        "wall": ("seat wall", "housing wall thickness", "sleeve wall", "radial wall of the seat"),
        "clearance": ("diametral gap", "diametral play", "clearance on diameter", "diametral clearance"),
        "tolerance": ("tolerance per mating diameter", "tolerance on each fit diameter",
                      "symmetric tolerance per diameter", "tolerance on both mating diameters"),
    },
    "planter": {
        "diameter": ("outside diameter", "outer diameter", "pot OD", "outer dia", "outside Ø"),
        "height": ("total height", "pot height", "overall height", "height", "height of the planter"),
        "wall": ("wall thickness", "sidewall", "wall", "side thickness", "pot wall"),
        "floor": ("bottom thickness", "base", "floor thickness", "base thickness", "floor"),
        "ribs": ("rib count", "number of ribs", "rib quantity", "qty of ridges", "spiral count"),
        "twist": ("turn angle", "twist", "total twist", "rib sweep", "overall rotation", "helix twist"),
        "drains": ("drain count", "number of holes", "drain quantity", "qty of drains", "hole count"),
        "bore": ("drain bore", "hole diameter", "drain hole dia", "diameter of each drain", "hole Ø"),
        "clearance": ("radial clearance", "radial gap", "gap per side", "tray clearance per side"),
    },
    "shaft": {
        "diameter": ("shaft OD", "shaft diameter", "shaft dia", "shaft Ø", "shaft outside diameter"),
        "length": ("shaft length", "overall shaft length", "shaft overall", "shaft OAL", "shaft axial length"),
        "wall": ("bushing wall", "bush wall thickness", "bushing radial thickness", "bush radial wall"),
        "height": ("barrel length", "bush length excluding flange", "bushing barrel length",
                   "bush body length", "bushing insertion depth", "bushing length without flange"),
        "flange": ("flange thickness", "axial flange thickness", "flange axial length", "flange thickness per bush"),
        "clearance": ("diametral clearance at both fits", "shared diametral gap",
                      "diametral play per fit", "common diametral clearance", "diameter gap both interfaces"),
        "tolerance": ("tolerance per mating diameter", "tolerance on each fit diameter",
                      "symmetric tolerance per diameter", "tol per mating dia"),
        "span": ("housing length", "housing span", "housing axial length", "overall housing length"),
        "shell": ("housing wall", "housing radial wall", "housing wall thickness", "housing shell thickness"),
    },
}

_AXES = {
    "length": ("X", "X dimension", "X length", "size along X", "X span", "X axis"),
    "width": ("Y", "Y dimension", "Y width", "size along Y", "Y span", "Y axis"),
    "thickness": ("Z", "Z dimension", "Z thickness", "size along Z", "Z height", "Z axis"),
}

# More conversational expressions and value-first drawing callouts.
_CALLOUTS = {
    "plate": {
        "length": ("{} long", "{} in length", "make it {} long", "{} end to end"),
        "width": ("{} wide", "{} in width", "make it {} wide", "{} across"),
        "thickness": ("{} thick", "use {} stock", "{} thick plate", "keep it {} thick"),
        "bore": ("Ø{} corner holes", "drill Ø{} through", "{} diameter holes"),
        "inset": ("{} in from each edge", "{} from both edges", "inset the centers by {}"),
        "diameter": ("{} across the pocket", "Ø{} recess", "make the pocket {} in diameter"),
        "depth": ("{} deep", "sink the pocket {}", "cut down {}"),
    },
    "ring": {
        "diameter": ("{} ring OD", "give the ring a {} OD", "ring outside diameter {}"),
        "bore": ("bore the ring to {}", "{} inside diameter ring", "leave a {} bore"),
        "height": ("both {} tall", "{} high", "{} in height", "make them {} tall"),
        "wall": ("{} thick sleeve", "leave {} in the seat wall", "{} thick housing wall"),
        "clearance": ("allow {} on diameter", "{} clearance diametrally", "leave {} diametral play"),
        "tolerance": ("hold each mating diameter to ±{}", "allow ±{} per mating diameter"),
    },
    "planter": {
        "diameter": ("{} OD", "{} across the outside", "make the pot {} in diameter"),
        "height": ("{} tall", "{} high", "make it {} in height"),
        "wall": ("{} walls", "{} thick sides", "leave the sides {} thick"),
        "floor": ("{} thick bottom", "leave {} in the base", "{} thick floor"),
        "ribs": ("{} ribs", "{} raised ridges", "give it {} ribs", "{} spirals in all"),
        "twist": ("turn through {}", "{} of twist", "twist by {}", "rotate the ribs {}"),
        "drains": ("{} drains", "drill {} holes", "{} drainage holes in all", "put in {} drains"),
        "bore": ("{} diameter drains", "drill each hole to {}", "Ø{} drain holes"),
        "clearance": ("{} on each side", "leave {} radially", "{} radial play in the tray"),
    },
    "shaft": {
        "diameter": ("Ø{} shaft", "shaft {} in diameter", "{} diameter shaft"),
        "length": ("shaft {} long", "{} long shaft", "make the shaft {} long"),
        "wall": ("{} thick bush walls", "bushing walls {} thick", "{} radial bush thickness"),
        "height": ("barrels {} long", "{} long bushing bodies", "each bush extends {} inside"),
        "flange": ("flanges {} thick", "{} thick flanges", "each flange {} thick"),
        "clearance": ("allow {} diametrally at both fits", "{} diametral gap per interface"),
        "tolerance": ("hold each mating diameter to ±{}", "±{} per mating diameter"),
        "span": ("housing {} long", "{} long housing", "make the housing {} long"),
        "shell": ("{} thick housing wall", "housing walls {} thick", "leave {} in the housing wall"),
    },
}

_OPENINGS = (
    "Could I get", "I'm looking for", "Can you draw up", "Hey, I need", "I'd like",
    "Let's try", "Please model", "Draw", "Can we do", "I could use", "I need",
    "Make me", "Would you sketch", "What I have in mind is", "Build", "Design",
)
_ASIDES = (
    "This is for a mockup.", "Here's what I have so far.", "Going off my sketch.",
    "It's for a project at home.", "These are the dimensions.", "Keep it simple please.",
    "I'm working from a rough drawing.", "Here's the spec.", "Just the basics for now.",
    "I measured the original.", "I've got these notes.", "It's a first draft.",
    "This is for a prototype.", "Here's what I wrote down.", "It's for a test print.",
)


def _quantity(field, value, rng, invalid=False):
    if field in {"drains", "ribs"}:
        return str(int(value)) + (" mm" if invalid else "")
    space = rng.choice(("", " ", " "))
    if field == "twist":
        unit = "cm" if invalid else rng.choice(("degrees", "deg"))
        return f"{value:+g}{space}{unit}"
    if invalid:
        return f"{value:g}{space}" + rng.choice(("degrees", "inches", "rad"))
    if rng.random() < 0.25:
        return f"{value / 10:g}{space}cm"
    return f"{value:g}{space}mm"


def _measure(family, field, value, axis, style, issue, rng):
    labels = _AXES[field] if axis else _NAMES[family][field]
    label = rng.choice(labels)
    q = _quantity(field, value, rng, invalid=issue == "invalid")
    if issue in {"conflict", "ambiguous"}:
        other = value + (1 if field in {"ribs", "drains", "twist"} else 0.1)
        alt = _quantity(field, other, rng)
        if issue == "ambiguous":
            return [(f"{label} {q} or {alt}", (field, field))]
        return [(f"{label} {q}", (field,)), (f"{label} {alt}", (field,))]

    if rng.random() < 0.35:
        if axis:
            phrase = rng.choice(("{} along ", "{} in ", "{} on ")).format(q) + _AXES[field][0]
        else:
            phrase = rng.choice(_CALLOUTS[family][field]).format(q)
    elif style == "spoken" and rng.random() < 0.6:
        phrase = rng.choice((
            f"{q} for the {label}", f"keep the {label} at {q}", f"{label} should be {q}",
            f"use {q} for {label}", f"set {label} to {q}", f"make the {label} {q}",
        ))
    elif rng.random() < 0.35:
        phrase = f"{q} {label}"
    else:
        sep = rng.choice((" ", "=", " ", ": ", " = ")) if style == "drawing" else rng.choice(
            (" ", " ", " of ", " at ", " = ", " should be ")
        )
        phrase = label + sep + q
    return [(phrase, (field,))]


def _render(subject, parts, style, rng):
    if style == "drawing":
        sep = rng.choice((" / ", " | ", " • ", "\n", "   ", " — ", "\n- "))
        text = sep.join([subject.removeprefix("a "), *parts])
        return text.upper() if rng.random() < 0.35 else text

    opening = rng.choice(_OPENINGS)
    ending = "?" if opening.startswith(("Can", "Could", "Would")) else "."
    title = f"{opening} {subject}{ending}"
    if style == "spoken" and rng.random() < 0.5:
        title += " " + rng.choice(_ASIDES)
    sep = rng.choice((", ", "; ", ". ", "\n", ", ")) if style == "brief" else ", "
    if style == "spoken" and len(parts) > 1:
        parts[-2:] = [f"{parts[-2]} and {parts[-1]}"]
    body = sep.join(parts)
    return f"{title} {body[0].upper()}{body[1:]}."


def _describe(program: Program, issue: str | None, rng: Random) -> Example:
    family = program.ops[0]
    style = rng.choice(("spoken", "spoken", "brief", "drawing"))
    subject = rng.choice(_SUBJECTS[family])
    # Numeric counts in the subject and optional drill phrase refer to fixed
    # topology. They never supply dimensions or variable pattern counts.
    head = tuple("ignore" for c in subject if c.isdigit())
    parts = []
    for op in program.ops:
        if op in _FEATURES:
            feature = rng.choice(_FEATURES[op])
            prefix = "" if style == "drawing" else rng.choice(("add ", "include ", "give it ", "use "))
            parts.append((prefix + feature, tuple("ignore" for c in feature if c.isdigit())))

    changed = rng.choice(tuple(program.values))
    axes = rng.choice(((), (), ("length", "width"), tuple(_AXES), (rng.choice(tuple(_AXES)),)))
    for field, value in program.values.items():
        problem = issue if field == changed else None
        if problem == "missing":
            continue
        axis = family == "plate" and field in axes
        parts.extend(_measure(family, field, value, axis, style, problem, rng))
    if issue == "unsupported":
        parts.append((rng.choice(_EXTRAS), ()))
    rng.shuffle(parts)
    text = _render(subject, [phrase for phrase, _ in parts], style, rng)
    roles = head + tuple(role for _, names in parts for role in names)
    if issue:
        return Example(text, None, ("ignore",) * len(roles))
    return Example(text, program, roles)


def example(i: int) -> Example:
    """Return one deterministic training row, independently of traversal order."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    if i < source.TRAIN_SIZE:
        return design_variation.example(i)
    program, issue = _scenario(i, Random(66_000_000 + i))
    return _describe(program, issue, Random(66_200_000 + i))
