"""Alternative wording of the indexed design_requests training set.

The dimensions, split, and clarification decisions belong to the source generator.
Only the surface form changes. Each phrase carries its own numeric role through
reordering, including the optional fixed count of corner holes.
"""

from random import Random

from formacad.data import design_requests as source
from formacad.data.design_requests import TRAIN_SIZE, Example
from formacad.data.design_schema import OPERANDS, Program


_SUBJECTS = {
    "plate": (
        "a rectangular base plate", "a flat rectangular plate", "a mounting plate",
        "a rectangular panel", "a flat plate", "a rectangular mounting plate",
        "a simple plate", "a rectangular plate",
    ),
    "ring": (
        "a ring and a matching seat of equal height",
        "a ring nested in a concentric sleeve with flush ends",
        "a ring in a coaxial housing of the same height",
        "a ring and its seat, flush at both ends",
        "a ring seated in a sleeve of equal height",
        "a ring with a concentric seat, both the same height",
    ),
    "planter": (
        "a cylindrical flower pot", "a straight-sided planter", "a round planter",
        "a cylindrical pot", "a round flowerpot", "a cylindrical planter",
        "a straight-sided plant pot", "a round plant pot",
    ),
}

# Features are also named independently of their dimensions. This matters when,
# for example, the only missing measurement is the gap for a requested saucer.
_FEATURES = {
    "drill": (
        "a through hole at each corner", "four corner through holes",
        "4 corner holes", "through holes in the corners", "corner mounting holes",
        "4 through holes, one per corner", "a hole through each corner",
    ),
    "pocket": (
        "a round recess in the center", "a central circular pocket",
        "a central circular depression on top", "a centered round pocket",
        "a round pocket in the middle", "a central recess",
    ),
    "spiral": (
        "raised spiral ribs", "a helical rib pattern", "twisted ribs on the outside",
        "spiral ribbing", "a spiral relief on the exterior", "raised helical ribs",
    ),
    "drain": (
        "drainage holes through the base", "a circular array of drain holes",
        "drains in the floor", "bottom drain holes", "a ring of drainage holes",
        "holes for drainage",
    ),
    "saucer": (
        "a matching saucer", "a fitted drip tray", "a catch tray underneath",
        "a saucer for the pot", "a matching drip tray", "a round saucer",
    ),
}

_EXTRAS = {
    "emboss a logo": ("emboss the logo", "include a raised logo"),
    "round every edge": ("fillet all the edges", "round off every edge"),
    "add a threaded stud": ("include a threaded stud", "fit a stud with threads"),
    "make a hexagonal cutout": ("cut out a hexagon", "include a hexagonal opening"),
    "include a hinged lid": ("add a lid on hinges", "fit a hinged cover"),
    "apply a bevel": ("add a beveled edge", "bevel the edge"),
    "also add a handle": ("give it a handle", "include a carrying handle"),
    "add a rectangular slot": ("cut a rectangular slot", "include a rectangular slot"),
}

# Each field has noun phrases, value-first callouts and instructions specific to
# the geometry. A common grammar can use the nouns in either numerical order.
_WORDS = {
    "length": (
        ("length", "plate length", "overall length", "length of the plate"),
        ("{} long", "{} in length", "{} overall length"),
        ("make it {} long", "give the plate a length of {}"),
    ),
    "width": (
        ("width", "overall width", "plate width", "width of the plate"),
        ("{} wide", "{} in width", "{} across"),
        ("make it {} wide", "give it a width of {}"),
    ),
    "thickness": (
        ("plate thickness", "thickness", "stock thickness", "material thickness"),
        ("{} thick", "{} thickness", "{} thick stock"),
        ("use stock {} thick", "make the plate {} thick"),
    ),
    "inset": (
        ("edge offset", "hole inset", "hole center offset", "distance from each edge"),
        ("{} from both edges", "{} edge inset", "{} hole offset"),
        ("offset the holes {} from each edge", "inset each hole by {}"),
    ),
    "depth": (
        ("recess depth", "pocket depth", "depth of cut", "depth of the pocket"),
        ("{} deep", "{} pocket depth", "{} deep recess"),
        ("cut the pocket {} deep", "sink the recess by {}"),
    ),
    ("plate", "diameter"): (
        ("pocket diameter", "recess diameter", "pocket dia", "diameter of the recess"),
        ("{} diameter pocket", "{} diameter recess", "{} pocket diameter"),
        ("make the pocket {} across", "cut a recess {} in diameter"),
    ),
    ("plate", "bore"): (
        ("hole diameter", "corner hole dia", "corner bore", "mounting hole diameter"),
        ("{} diameter holes", "{} corner bores", "{} through holes"),
        ("drill each hole {} in diameter", "make the corner holes {} across"),
    ),
    "height": (
        ("height", "overall height", "full height", "total height"),
        ("{} high", "{} tall", "{} in height"),
        ("make it {} tall", "use a height of {}"),
    ),
    ("ring", "diameter"): (
        ("ring OD", "ring outer diameter", "outside diameter of the ring", "ring outside dia"),
        ("{} ring OD", "{} outside diameter ring", "{} ring outer diameter"),
        ("give the ring an OD of {}", "make the outside diameter of the ring {}"),
    ),
    ("ring", "bore"): (
        ("ring ID", "ring bore", "ring inner diameter", "inside diameter of the ring"),
        ("{} ring bore", "{} ring ID", "{} inside diameter ring"),
        ("bore the ring to {}", "give the ring an inside diameter of {}"),
    ),
    ("ring", "wall"): (
        ("seat wall", "sleeve wall thickness", "seat wall thickness", "housing wall"),
        ("{} sleeve wall", "{} thick seat wall", "{} housing wall thickness"),
        ("make the seat wall {} thick", "use {} for the sleeve wall"),
    ),
    ("ring", "clearance"): (
        ("diametral clearance", "diameter gap", "diametral play", "clearance on diameter"),
        ("{} clearance on diameter", "{} diametral gap", "{} diametral clearance"),
        ("allow {} of diametral play", "leave a diametral gap of {}"),
    ),
    "tolerance": (
        ("tolerance per mating diameter", "symmetric tolerance on both mating diameters",
         "tolerance on each mating diameter"),
        ("{} tolerance per mating diameter", "{} symmetric tolerance on each fit diameter"),
        ("hold each mating diameter to {} tolerance", "allow {} tolerance on both mating diameters"),
    ),
    ("planter", "diameter"): (
        ("outer diameter", "pot OD", "outside diameter", "planter diameter", "outside dia"),
        ("{} OD", "{} outside diameter", "{} outer diameter"),
        ("give the pot an OD of {}", "make it {} in outside diameter"),
    ),
    ("planter", "wall"): (
        ("wall thickness", "side wall", "wall", "sidewall thickness", "pot wall thickness"),
        ("{} walls", "{} thick walls", "{} wall thickness"),
        ("make the sides {} thick", "use {} for the wall thickness"),
    ),
    "floor": (
        ("bottom thickness", "floor", "base thickness", "floor thickness", "pot base"),
        ("{} thick bottom", "{} floor", "{} thick base"),
        ("make the bottom {} thick", "leave {} of material in the floor"),
    ),
    "ribs": (
        ("rib count", "number of ribs", "spiral rib count", "number of helical ribs"),
        ("{} ribs", "{} raised ribs", "{} spiral ribs", "{} helical ribs"),
        ("run {} ribs around the outside", "use {} spiral ribs"),
    ),
    "twist": (
        ("twist", "total twist", "twist angle", "rib rotation", "overall twist"),
        ("{} twist", "{} of total twist", "{} rib twist"),
        ("twist the ribs through {}", "give each rib a total twist of {}"),
    ),
    "drains": (
        ("drain count", "number of drains", "drain hole count", "number of drainage holes"),
        ("{} drains", "{} drain holes", "{} drainage holes"),
        ("space {} drains evenly", "drill {} holes for drainage"),
    ),
    ("planter", "bore"): (
        ("drain bore", "drain hole diameter", "drain diameter", "diameter of each drain"),
        ("{} diameter drains", "{} drain bores", "{} diameter drain holes"),
        ("drill each drain to {}", "make each drain hole {} across"),
    ),
    ("planter", "clearance"): (
        ("radial clearance", "saucer gap per side", "radial gap", "tray clearance per side"),
        ("{} radial clearance", "{} gap per side", "{} radial gap at the saucer"),
        ("leave {} on each side of the pot", "allow {} radial clearance in the tray"),
    ),
}


def _scenario(i: int):
    # Replay the source RNG only through its choice of the affected field. For
    # extras, reuse its actual selection instead of duplicating label sampling.
    rng = Random(65_000_000 + i)
    family = source.FAMILIES[i % 3]
    ops = rng.choice(source.VARIANTS[family])
    program = source.dimensions(ops, i // 3, source.TRAIN_ANCHORS[family], rng)
    issue = {0: "missing", 1: "conflict", 2: "unsupported"}.get(i % 20)
    changed = extra = None
    if issue in {"missing", "conflict"}:
        rng.randrange(7)  # opening verbs in design_requests.describe
        rng.choice(source._SUBJECTS[family])
        for op in ops[1:]:
            if op != "seat":
                rng.choice(source._FEATURES[op])
        changed = rng.choice(tuple(program.values))
    elif issue == "unsupported":
        text = source.describe(program, issue, rng).text
        extra = next(phrase for phrase in _EXTRAS if phrase in text)
    return program, issue, changed, extra


def _quantity(field, value, rng):
    if field in {"drains", "ribs"}:
        return str(int(value))
    space = rng.choice((" ", " ", " ", ""))
    if field == "twist":
        angle = f"{value:+g}" if rng.random() < 0.75 else f"{value:g}"
        return angle + space + "deg"
    if rng.random() < 0.22:
        return f"{value / 10:g}{space}cm"
    return f"{value:g}{space}mm"


def _measure(family, field, value, prose, rng):
    q = _quantity(field, value, rng)
    names, callouts, instructions = _WORDS[field if field in _WORDS else (family, field)]
    name = rng.choice(names)
    if prose:
        return rng.choice((
            f"set the {name} to {q}", f"use {q} for the {name}", f"make the {name} {q}",
            *instructions, *instructions,
        )).format(q)
    if rng.random() < 0.42:
        return rng.choice(callouts).format(q)
    return name + rng.choice((" ", " ", " ", " of ", ": ", " = ", " at ")) + q


def _sentence(text):
    return text[0].upper() + text[1:] + "."


def _join(phrases):
    return ", ".join(phrases[:-1]) + " and " + phrases[-1] if len(phrases) > 1 else phrases[0]


def _render(subject, phrases, style, rng):
    if style == "drawing":
        sep = rng.choice((" | ", "\n", "\n- ", " / ", "  •  ", " — "))
        text = sep.join([subject.removeprefix("a "), *phrases])
        return text.upper() if rng.random() < 0.3 else text
    start = rng.choice((
        "I need", "Can you model", "Please make", "Design", "I'd like", "Draw",
        "Create", "I want", "Please draw up", "Model", "Let's make", "Build",
    ))
    title = f"{start} {subject}" + ("?" if start == "Can you model" else ".")
    if style == "brief":
        sep = rng.choice((", ", "; ", "\n", ". ", " / "))
        body = _sentence(sep.join(phrases))
        if sep == ". ":
            body = " ".join(map(_sentence, phrases))
        return f"{title} {body}"
    sentences = []
    while phrases:
        size = rng.choice((1, 1, 2, 2, 3))
        sentences.append(_sentence(_join(phrases[:size])))
        phrases = phrases[size:]
    if rng.random() < 0.28:
        title += " " + rng.choice((
            "Here are the details.", "Please follow these notes.", "Keep it simple.",
            "This is for a prototype.", "That's the basic idea.", "A draft is fine.",
        ))
    return " ".join([title, *sentences])


def _describe(program: Program, issue, changed, extra, rng: Random) -> Example:
    family = program.ops[0]
    style = rng.choice(("prose", "prose", "brief", "brief", "drawing"))
    subject = rng.choice(_SUBJECTS[family])
    features = [(op, rng.choice(_FEATURES[op])) for op in program.ops if op in _FEATURES]
    rng.shuffle(features)
    attached = rng.randint(0, len(features))
    head = [noun for _, noun in features[:attached]]
    if head:
        subject += " with " + _join(head)
    separate = dict(features[attached:])

    groups = []
    for op in program.ops:
        items = []
        for field in OPERANDS[op]:
            if field == changed and issue == "missing":
                continue
            value = program.values[field]
            wording = _measure(family, field, value, style == "prose", rng)
            items.append((wording, field))
            if field == changed and issue == "conflict":
                other = value + (1 if field in {"ribs", "drains", "twist"} else 0.1)
                items.append((_measure(family, field, other, style == "prose", rng), field))
        rng.shuffle(items)
        if op in separate:
            noun = separate[op]
            prefix = "" if style == "drawing" else rng.choice(("add ", "include ", "provide "))
            items.insert(0, (prefix + noun, "ignore" if "4" in noun else None))
        groups.append(items)
    rng.shuffle(groups)
    parts = [part for group in groups for part in group]
    if extra:
        parts.insert(rng.randrange(len(parts) + 1), (rng.choice((extra, *_EXTRAS[extra])), None))
    if rng.random() < 0.6:
        rng.shuffle(parts)
    text = _render(subject, [phrase for phrase, _ in parts], style, rng)
    roles = tuple("ignore" for noun in head if "4" in noun)
    roles += tuple(role for _, role in parts if role)
    if issue:
        return Example(text, None, ("ignore",) * len(roles))
    return Example(text, program, roles)


def example(i: int) -> Example:
    """Preserve exactly one quarter of each family and clarification category."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    # Family and issue repeat every lcm(3, 20) rows. Choose one of four
    # consecutive occurrences in each stratum using a dedicated random stream.
    group, offset = divmod(i, 240)
    occurrence, stratum = divmod(offset, 60)
    if Random(65_100_000 + group * 60 + stratum).randrange(4) == occurrence:
        return source.example(i)
    return _describe(*_scenario(i), Random(65_200_000 + i))
