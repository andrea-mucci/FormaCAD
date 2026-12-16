"""Matched instructions with exact source phrases for a complete drawing.

Each quartet belongs to a single training group. Rows 0 and 1 exchange only
the clauses labelling two dimensions, keeping every quantity in place. Rows 2
and 3 introduce ambiguity and contradiction in either order, one per drawing.
Neither edit changes the numerical stream. Only complete rows have spans.
"""

from functools import lru_cache
from random import Random

from formacad.data import design_bindings, design_diverse, design_requests
from formacad.data import design_scope as previous
from formacad.data.design_requests import Example
from formacad.data.design_schema import Program

GROUPS = 24_000
TRAIN_SIZE = previous.TRAIN_SIZE + 4 * GROUPS

_START = {
    "shaft": (
        "Run a centred shaft through a housing with matching bushes flanged outwards",
        "Put a flanged bush at each end of a housing, flanges outside, and centre the shaft",
        "Fit a centered shaft in a housing with identical end bushings flanged out",
        "Centre a shaft in a round housing between opposed bushes with external flanges",
        "I need a shaft centered in a housing with a bushing per end, flanges outside",
        "Center the shaft in a tubular housing with identical bushes flanged out",
    ),
    "planter": (
        "Draw an open round planter with straight vertical sides",
        "Make me a cylindrical pot for a plant",
        "I need a round flowerpot with parallel walls",
        "Please model a cylindrical planter, open at the top",
    ),
}
_SHAFT = {
    "diameter": (
        "turn the shaft to diameter {}",
        "the shaft measures {} across",
        "shaft OD {}",
        "use a {} diameter shaft",
        "{} for the shaft diameter",
    ),
    "length": (
        "the full length of the shaft is {}",
        "cut the shaft {} long",
        "shaft length {}",
        "allow {} end to end on the shaft",
        "{} overall shaft length",
    ),
    "height": (
        "the length of each bush inside the housing is {}",
        "bushing barrel length {}",
        "each bush enters the housing by {}",
        "insert the bushings {} from each end",
        "{} of each bushing goes into the housing",
        "each barrel reaches {} into the tube",
        "allow {} per bush excluding the flange",
        "bushing length without the flange {}",
        "each bush is {} long inside the housing",
        "bush penetration {}",
    ),
    "span": (
        "the housing runs {} end to end",
        "housing length {}",
        "use a {} long housing",
        "make the housing {} long",
        "{} between housing faces",
        "housing span {}",
    ),
    "flange": (
        "each flange is {} thick",
        "allow {} axially per flange",
        "flange thickness {}",
        "use {} thick flanges",
        "leave {} on each flange in the axial direction",
    ),
    "wall": (
        "each bushing has a {} wall",
        "leave {} on the barrel wall",
        "bushing wall thickness {}",
        "make the bush wall {} thick",
        "{} radial thickness on each bush",
        "give the bushings {} walls",
    ),
    "shell": (
        "the housing wall measures {}",
        "leave {} for the housing wall",
        "housing wall thickness {}",
        "make the housing wall {} thick",
        "{} radial thickness on the tube",
        "give the housing a {} wall",
    ),
    "tolerance": (
        "allow {} tolerance on each mating diameter",
        "tolerance per fitted diameter {}",
        "{} tolerance on every mating diameter",
        "hold each fit diameter to {} tolerance",
    ),
}
_POT = {
    "diameter": (
        "the pot is {} across the outside",
        "use an outside body diameter of {}",
        "body OD {}",
        "{} for the outside diameter of the pot",
    ),
    "height": (
        "the body stands {} high",
        "{} from the underside to the rim",
        "pot height {}",
        "give the pot a total height of {}",
    ),
    "wall": (
        "leave {} along the sides",
        "side wall thickness {}",
        "{} for the upright wall",
        "make the sides {} thick",
        "the side wall measures {}",
    ),
    "floor": (
        "leave {} in the base",
        "floor thickness {}",
        "{} for the bottom wall",
        "make the base {} thick",
        "the floor measures {}",
    ),
    "ribs": ("use {} raised spiral ribs outside", "add {} helical ridges on the outside"),
    "twist": (
        "twist the ribs {} {turn} going up viewed from above",
        "each rib sweeps {} {turn} from base to rim looking down",
    ),
    "bore": ("drill each drain {} in diameter", "drain bore {}", "{} diameter per hole"),
    "drains": ("space {} drains in a circle on the floor", "add {} evenly spaced bottom drains"),
}
_GAP = {
    "radial": ("{} clearance per side", "radial clearance {}", "allow {} on each side"),
    "diametral": ("{} clearance on diameter", "diametral clearance {}", "allow {} diametral play"),
}
_AMBIGUOUS = {
    "height": (
        "the length of each bush is {}",
        "bushing length {}",
        "make each bushing {} long",
        "allow {} for each bush",
        "{} for the length of a bushing",
        "bush length {}",
    ),
    "diameter": (
        "use {} for a diameter, inside or outside",
        "{} across, inside or outside",
        "diameter {} with the reference surface undecided",
    ),
    "clearance": ("gap {}", "clearance {}", "{} of play"),
    "twist": ("twist the ribs by {}", "each rib sweeps {}"),
}
# The first note follows from the dimensions or the requested geometry.
# Pair it with an incompatible note, also using just words.
_NOTES = {
    "shaft": (
        ("keep the flanges outside", "keep the flanges inside"),
        ("leave a gap at both fits", "leave no gap at either fit"),
        (
            "the shaft must exceed the housing in length",
            "the shaft must be shorter than the housing",
        ),
        (
            "use different wall thicknesses for bushes and housing",
            "use equal wall thicknesses for bushes and housing",
        ),
        ("use matching bushings", "use bushings of different lengths"),
        ("both barrels should stop short of the middle", "both barrels must reach the middle"),
        ("let the shaft project at both ends", "the shaft must end flush with the housing"),
        ("keep the shaft centred", "move the shaft off centre"),
    ),
    "planter": (
        ("make the base and sides different thicknesses", "make the base and sides equally thick"),
        ("keep the sides vertical", "taper the sides"),
        (
            "the interior must be narrower than the exterior",
            "the inside and outside diameters must match",
        ),
        ("the pot must be round", "the pot must be square"),
        ("leave material in the base", "omit the base entirely"),
    ),
}


def _drawing(group, rng):
    cycle, slot = divmod(group, 4)
    if slot < 3:
        rank = cycle * 3 + slot
        ops = ("shaft", "bushings", "housing") + (("spacer",) if rank % 2 else ())
        graph = design_diverse.shaft_dimensions(ops, rank, design_diverse.SHAFT_ANCHORS, rng)
        # Unique diameter/length pair. New hundredths distinguish previous grids.
        length = (round(graph.values["length"] * 100) + 8) / 100
        wall, shell = rng.sample(range(38, 76), 2)
        return Program(
            ops, {**graph.values, "length": length, "wall": wall / 10, "shell": shell / 10}
        )
    variants = design_requests.VARIANTS["planter"]
    ops = variants[cycle % len(variants)]
    anchors = design_requests.TRAIN_ANCHORS["planter"]
    graph = design_requests.dimensions(ops, cycle, anchors, rng)
    # Both orientations respect the floor split. A distinct diameter per group
    # avoids collisions even when another group exchanges the same wall values.
    wall, floor = rng.sample(anchors, 2)
    diameter = (70_008 + 10 * ((cycle * 7919) % 7000)) / 1000
    return Program(
        ops, {**graph.values, "diameter": diameter, "wall": wall / 10, "floor": floor / 10}
    )


def _forms(graph, basis, rng):
    shaft = graph.ops[0] == "shaft"
    forms = {key: rng.choice(options) for key, options in (_SHAFT if shaft else _POT).items()}
    if basis:
        fit = (
            rng.choice((" at both fits", " at each interface"))
            if shaft
            else " for the fitted saucer"
        )
        forms["clearance"] = rng.choice(_GAP[basis]) + fit
    return forms


def _ambiguous(graph, rng):
    if graph.ops[0] == "shaft":
        key = "height" if rng.randrange(5) else "clearance"
    else:
        key = rng.choice([k for k in ("diameter", "twist", "clearance") if k in graph.values])
    form = rng.choice(_AMBIGUOUS[key])
    if key == "clearance":
        form += " at both fits" if graph.ops[0] == "shaft" else " for the fitted saucer"
    return key, form


@lru_cache(maxsize=1)
def _quartet(group):
    rng = Random(71_000_000 + group)
    graph = _drawing(group, rng)
    family = graph.ops[0]
    other = "shell" if family == "shaft" else "floor"
    basis = rng.choice(("radial", "diametral")) if "clearance" in graph.values else None
    turn = None
    if "twist" in graph.values:
        turn = "clockwise" if graph.values["twist"] < 0 else "counterclockwise"
    forms = _forms(graph, basis, rng)
    missing, vague = _ambiguous(graph, rng)
    intro = rng.choice(_START[family])
    if "spacer" in graph.ops:
        intro += ". Add " + rng.choice(design_bindings._FEATURES["spacer"])
    keys = list(graph.values)
    rng.shuffle(keys)
    amounts = [
        design_bindings._quantity(k, graph.values[k], family, basis, turn, rng) for k in keys
    ]
    good, bad = rng.choice(_NOTES[family])
    note_slot = rng.randrange(len(keys) + 1)
    use_note = bool(rng.randrange(2))
    sep = rng.choice((", ", "; ", ". ", "\n"))
    complete, edited = [], []
    omitted_row = rng.randrange(2)
    for swap in range(2):
        if swap:
            a, b = keys.index("wall"), keys.index(other)
            keys[a], keys[b] = keys[b], keys[a]
            graph = Program(
                graph.ops,
                {
                    **graph.values,
                    "wall": graph.values[other],
                    other: graph.values["wall"],
                },
            )
        sources = {k: forms[k].format(q, turn=turn) for k, q in zip(keys, amounts, strict=True)}

        def describe(clauses, note):
            if note:
                clauses.insert(note_slot, note)
            return intro + ". " + sep.join(clauses) + "."

        text = describe(list(sources.values()), good if use_note else None)
        complete.append((Example(text, graph, tuple(keys)), None, turn, basis, "complete", sources))
        phrases = list(sources.values())
        if swap == omitted_row:
            position = keys.index(missing)
            phrases[position] = vague.format(amounts[position])
            negative = describe(phrases, good if use_note else None)
            label, issue = missing, "omission"
        else:
            negative = describe(phrases, bad)
            label, issue = None, "conflict"
        edited.append(
            (Example(negative, None, ("ignore",) * len(keys)), label, None, None, issue, None)
        )
    return (*complete, *edited)


def annotated(i: int):
    """Preserve the previous supervision, adding a source-phrase mapping when known."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    if i < previous.TRAIN_SIZE:
        return *previous.annotated(i), None
    group, offset = divmod(i - previous.TRAIN_SIZE, 4)
    *fields, sources = _quartet(group)[offset]
    return *fields, (sources.copy() if sources else None)


def example(i: int) -> Example:
    return annotated(i)[0]
