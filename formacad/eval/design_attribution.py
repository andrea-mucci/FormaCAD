"""Synthetic, independently written requests for an attribution experiment.

A pair consists of a full brief and a defective version. The unit of
resampling is the cluster, since some clusters share both their wording and
their ordered numerical literals. No fitting data or model code is used.
"""

import re

from formacad.data.design_schema import Program

_FIELD = re.compile(r"{([a-z]+)}")


def _dimension(integer, cluster):
    # A different thousandths suffix per independent drawing. Skip trailing
    # zeros to keep the literal intact even after a float round trip.
    index = (cluster * 137 + 41) % 810
    return integer + (101 + index // 9 * 10 + index % 9) / 1000


def _thicknesses(index, second, labels, reverse):
    """Exchange just the noun phrases, leaving both numbers in place."""
    style = (
        "Make the {} {value} mm thick.",
        "I need {value} mm of material in the {}.",
        "The {} should be {value} mm thick.",
        "Use a thickness of {value} mm for the {}.",
    )[index % 4]
    keys = ("wall", second)
    if reverse:
        keys = keys[::-1]
    return [style.format(labels[key], value="{" + key + "}") for key in keys]


def _shaft(i, reverse):
    spacer = bool((i // 6 + i) % 2)
    ops = ("shaft", "bushings", "housing") + (("spacer",) if spacer else ())
    a, b = 3.1 + (i * 3 % 8) / 10, 4.1 + (i * 5 % 9) / 10
    if i % 4 in (1, 2):
        a, b = b, a
    v = dict(
        diameter=_dimension(12 + i * 7 % 23, i),
        length=96 + i * 11 % 53,
        span=55 + i * 13 % 28,
        height=10 + i * 5 % 14,
        flange=1.5 + (i * 5 % 12) / 10,
        wall=round(b if reverse else a, 1),
        shell=round(a if reverse else b, 1),
        clearance=(14 + i * 7 % 23) / 100,
        tolerance=(12 + i * 11 % 36) / 1000,
    )
    intro = (
        "Draw a centred shaft in a tubular housing with matching flanged bushings at opposite ends.",
        "Fit a flanged bush into each end of a round housing and centre a solid shaft through them.",
        "I need a shaft guide with twin flanged bushings facing outwards in a cylindrical housing.",
        "For a roller mockup, put a bush at either end of the housing, flanges outside, and centre the shaft.",
        "Model a plain shaft supported by opposed flanged bushes in a common cylindrical housing.",
        "Please draw the housing, both outward-facing flanged bushings and their shared shaft on the same axis.",
    )[i % 6]
    end = (
        (
            "Fill the gap between the bushes with a matching tubular spacer.",
            "Slip a spacer sleeve between the inner ends, flush with both barrels.",
            "Add a spacer matching the barrel diameters to bridge the space inside.",
        )
        if spacer
        else (
            "Keep the gap between the bushes open.",
            "Leave the shaft exposed between the barrel tips.",
            "I want empty space between the inboard ends of the bushings.",
        )
    )[(i // 3) % 3]
    diameter, length = (
        ("Turn the shaft to {diameter} mm diameter.", "Cut the shaft to {length} mm overall."),
        ("Use a shaft diameter of {diameter} mm.", "The shaft is {length} mm long."),
        ("Allow {diameter} mm for the shaft OD.", "The shaft measures {length} mm end to end."),
        ("I need a {diameter} mm diameter shaft.", "Keep the full shaft length at {length} mm."),
    )[(i // 3) % 4]
    height, flange = (
        ("Each bush reaches {height} mm into the housing.", "Make each flange {flange} mm thick."),
        (
            "The bushing barrel length is {height} mm excluding the flange.",
            "Use {flange} mm for the axial flange thickness.",
        ),
        (
            "Run the bushes {height} mm in from each housing face.",
            "Leave {flange} mm of flange outside each face.",
        ),
        (
            "Give each bush {height} mm of engagement inside the housing.",
            "The flange thickness is {flange} mm.",
        ),
    )[(i // 4 + i) % 4]
    span = (
        "Cut the housing to a length of {span} mm.",
        "Use {span} mm between the end faces of the housing.",
        "The housing spans {span} mm along the axis.",
        "Keep the bare housing {span} mm long.",
    )[(i // 5) % 4]
    first, second = _thicknesses(
        i // 2,
        "shell",
        {
            "wall": ("bushing barrel wall", "bush wall", "bushing wall")[i % 3],
            "shell": ("housing wall", "housing shell", "housing tube wall")[i % 3],
        },
        reverse,
    )
    clearance, tolerance = (
        (
            "Give both fits {clearance} mm diametral clearance.",
            "Allow plus or minus {tolerance} mm on each mating diameter.",
        ),
        (
            "At both interfaces the bore should exceed the mating OD by {clearance} mm.",
            "Each mating diameter can vary by {tolerance} mm either way.",
        ),
        (
            "Use the same diametral gap of {clearance} mm inside and outside the bushes.",
            "Hold each fit diameter to within {tolerance} mm either side of nominal.",
        ),
        (
            "Leave {clearance} mm clearance on diameter at both fits.",
            "The tolerance per mating diameter is plus or minus {tolerance} mm.",
        ),
    )[(i + i // 6) % 4]
    # Spread the cues over different positions, including distant wall labels.
    notes = [diameter, length, first, height, flange, span, second, clearance, tolerance]
    order = (
        (0, 1, 5, 2, 6, 3, 4, 7, 8),
        (5, 2, 0, 1, 3, 6, 4, 8, 7),
        (7, 8, 2, 6, 4, 3, 1, 0, 5),
        (3, 4, 5, 1, 2, 7, 8, 6, 0),
        (1, 0, 8, 7, 3, 2, 4, 5, 6),
        (2, 6, 0, 5, 1, 4, 3, 8, 7),
        (8, 7, 4, 2, 5, 6, 3, 0, 1),
        (4, 3, 2, 0, 1, 6, 5, 7, 8),
    )[i % 8]
    return ops, v, [intro, *(notes[k] for k in order), end]


def _planter(i, reverse):
    # Three independent briefs for every subset of optional features.
    features = tuple(op for bit, op in enumerate(("spiral", "drain", "saucer")) if i & (1 << bit))
    ops = ("planter", *features)
    a, b = 3.2 + (i * 5 % 9) / 10, 4.5 + (i * 7 % 15) / 10
    if i // 2 % 2:
        a, b = b, a
    v = dict(
        diameter=_dimension(86 + i * 19 % 92, 48 + i),
        height=77 + i * 19 % 101,
        wall=round(b if reverse else a, 1),
        floor=round(a if reverse else b, 1),
    )
    first, second = _thicknesses(
        i // 3,
        "floor",
        {
            "wall": ("side wall", "vertical wall", "pot wall")[i % 3],
            "floor": ("bottom", "base", "pot floor")[i % 3],
        },
        reverse,
    )
    intro = (
        "Model an open cylindrical planter for a kitchen windowsill.",
        "I'd like a straight-sided round plant pot.",
        "Could you draw a cylindrical planter for my herbs?",
        "Make an open, round planter with vertical sides.",
        "Please lay out a cylindrical flowerpot for a nursery display.",
    )[i % 5]
    diameter = (
        "The body OD before ornament is {diameter} mm."
        if "spiral" in ops
        else "Use an outside diameter of {diameter} mm."
    )
    height = (
        "Set the pot height to {height} mm.",
        "Measure {height} mm from the underside of the pot to its rim.",
        "The pot itself stands {height} mm tall.",
    )[i // 8]
    notes = [
        [intro, diameter, first, second, height],
        [intro, first, height, diameter, second],
        [intro, height, diameter, first, second],
    ][i % 3]
    if "spiral" in ops:
        v.update(
            ribs=9 + i * 3 % 11, twist=(1 if (i // 2 + i // 8) % 2 else -1) * (31 + i * 7 % 104)
        )
        direction = "counterclockwise" if v["twist"] > 0 else "clockwise"
        notes.extend(
            [
                (
                    "Add {ribs} evenly spaced raised spiral ribs outside.",
                    "Run {ribs} raised helical ribs around the outside at equal spacing.",
                    "Decorate the exterior with {ribs} evenly distributed spiral ridges.",
                )[i // 8],
                "Viewed from above, each rib turns {twist} degrees "
                + direction
                + " from base to rim.",
            ]
        )
    if "drain" in ops:
        v.update(drains=3 + (i * 5 % 7), bore=(62 + i * 3 % 7) / 10)
        notes.extend(
            [
                "Space {drains} through drains evenly on a circle halfway out to the nominal outer radius.",
                (
                    "Give each drain a diameter of {bore} mm.",
                    "Bore the drains to {bore} mm diameter.",
                )[i % 2],
            ]
        )
    if "saucer" in ops:
        v["clearance"] = (13 + i * 11 % 17) / 10
        notes.append(
            (
                "Include a matching saucer with {clearance} mm radial clearance to the widest part of the pot.",
                "Fit a saucer below, leaving {clearance} mm per side from the pot's outermost surface.",
                "Size the saucer for a radial gap of {clearance} mm beyond the pot's widest outline.",
            )[i % 3]
        )
    return ops, v, notes


def _plate(i):
    ops = ("plate",) + (("drill",) if i % 2 else ()) + (("pocket",) if i % 4 >= 2 else ())
    v = dict(
        length=_dimension(105 + i * 29 % 93, 72 + i),
        width=58 + i * 7 % 37,
        thickness=12 + i * 5 % 11,
    )
    intro = (
        "Draw a flat rectangular base plate for a small fixture.",
        "Please model a rectangular plate with square corners.",
        "I need a rectangular plate for the test bench.",
        "Start my layout with a rectangular mounting plate.",
        "Lay out a simple rectangular tooling plate.",
    )[i % 5]
    notes = [
        intro,
        *(
            (
                "Cut the length to {length} mm.",
                "Make it {width} mm wide.",
                "Use {thickness} mm thick stock.",
            ),
            (
                "The plate is {thickness} mm thick.",
                "Allow {length} mm along X.",
                "Use {width} mm across Y.",
            ),
            (
                "Keep the width at {width} mm.",
                "I need a thickness of {thickness} mm.",
                "Overall length is {length} mm.",
            ),
        )[i % 3],
    ]
    if "drill" in ops:
        v.update(bore=(52 + i * 7 % 37) / 10, inset=12 + i * 5 % 9)
        notes.extend(
            [
                "Put a {bore} mm diameter through hole at each corner.",
                "Set each centre {inset} mm from both adjacent edges.",
            ]
        )
    if "pocket" in ops:
        v.update(diameter=21 + i * 5 % 17, depth=(31 + i * 13 % 56) / 10)
        notes.extend(
            [
                "Mill a round flat-bottom pocket of diameter {diameter} mm at the centre of the top face.",
                "Stop at a depth of {depth} mm.",
            ]
        )
    return ops, v, notes


def _ring(i):
    v = dict(
        diameter=_dimension(45 + i * 13 % 51, 96 + i),
        bore=16 + i * 7 % 23,
        height=8 + i * 5 % 23,
        wall=(31 + i * 7 % 43) / 10,
        clearance=(11 + i * 5 % 29) / 100,
        tolerance=(11 + i * 7 % 32) / 1000,
    )
    intro = (
        "Please draw a plain ring with a separate cylindrical seat around it.",
        "Model the ring and its surrounding seat as concentric parts.",
        "I need a ring inside a matching annular seat, flush at both ends.",
        "For a fit sample, nest a plain ring in a round seat.",
    )[i % 4]
    diameter, bore, height, wall = (
        (
            "Turn the ring to an OD of {diameter} mm.",
            "Bore the ring to {bore} mm diameter.",
            "Both pieces stand {height} mm tall.",
            "Leave a {wall} mm wall on the seat.",
        ),
        (
            "The ring outside diameter is {diameter} mm.",
            "Make the ring ID {bore} mm.",
            "Use an axial length of {height} mm for both.",
            "Give the seat a radial thickness of {wall} mm.",
        ),
        (
            "I need {diameter} mm across the outside of the ring.",
            "Use a {bore} mm diameter through bore in the ring.",
            "Keep both heights at {height} mm.",
            "The seat wall should be {wall} mm thick.",
        ),
    )[i % 3]
    clearance, tolerance = (
        (
            "Allow {clearance} mm diametral clearance.",
            "Apply plus or minus {tolerance} mm to each mating diameter.",
        ),
        (
            "Size the seat bore {clearance} mm larger than the ring OD.",
            "Each mating diameter may vary by {tolerance} mm in either direction.",
        ),
        (
            "Use a gap on diameter of {clearance} mm.",
            "Hold both mating diameters individually to plus or minus {tolerance} mm.",
        ),
    )[i // 8]
    return (
        ("ring", "seat"),
        v,
        [
            intro,
            *(
                (diameter, bore, height, wall, clearance, tolerance),
                (wall, height, bore, diameter, tolerance, clearance),
                (clearance, tolerance, diameter, height, bore, wall),
                (height, diameter, bore, clearance, tolerance, wall),
                (bore, wall, diameter, height, tolerance, clearance),
            )[i % 5],
        ],
    )


# Each missing value is explicitly withdrawn. The obsolete numeral is retained
# to prevent a mere count of dimensions from deciding whether a brief is usable.
_OMISSIONS = {
    "shaft": (
        ("height", "insertion depth of each bushing barrel"),
        ("shell", "housing wall thickness"),
        ("clearance", "diametral clearance at both fits"),
        ("length", "overall length of the shaft"),
        ("flange", "axial thickness of the flanges"),
        ("diameter", "shaft diameter"),
        ("span", "axial length of the housing"),
        ("tolerance", "symmetric tolerance on each mating diameter"),
        ("wall", "bushing barrel wall thickness"),
    ),
    "planter": (
        ("wall", "pot wall thickness"),
        ("floor", "thickness of the pot bottom"),
        ("diameter", "outside diameter of the plain pot body"),
        ("height", "height of the pot"),
    ),
    "plate": (
        ("length", "plate length"),
        ("thickness", "plate thickness"),
        ("width", "plate width"),
    ),
    "ring": (
        ("diameter", "outside diameter of the ring"),
        ("wall", "seat wall thickness"),
        ("bore", "ring bore diameter"),
        ("height", "height shared by the ring and seat"),
        ("clearance", "diametral clearance"),
        ("tolerance", "symmetric tolerance on each mating diameter"),
    ),
}

_UNSUPPORTED = {
    "shaft": (
        "Cut a keyway along the shaft.",
        "Add an oil groove inside each bushing.",
        "Cross-drill the housing for a grease fitting.",
        "Put a retaining clip groove near each end of the shaft.",
        "Add mounting ears to the housing.",
        "Thread the exposed ends of the shaft.",
    ),
    "planter": (
        "Add an embossed leaf on the front.",
        "Put a carrying handle on either side.",
        "Turn the top edge out into a rolled lip.",
        "Include an internal divider across the middle.",
        "Add a row of ventilation slots in the side.",
    ),
    "plate": (
        "Chamfer the top perimeter.",
        "Add a dovetail channel down the long centreline.",
        "Round off the underside edges.",
        "Cut a cable notch in the left edge.",
        "Put a raised locating boss by the short edge.",
    ),
    "ring": (
        "Split the seat lengthwise for clamping.",
        "Put a snap ring groove in the ring bore.",
        "Give the seat a hexagonal exterior.",
        "Add a lubrication port through the side of the seat.",
        "Etch an alignment mark on the top of each part.",
    ),
}

# These are simultaneous constraints, never requests for an edit. Each clashes
# with the explicit dimensions in the corresponding complete brief.
_CONFLICTS = {
    "shaft": (
        "The housing and bushing walls must also be exactly the same thickness.",
        "The shaft must also be shorter than the bare housing.",
        "The flange thickness must also match the housing wall thickness.",
        "Both fits must also have zero diametral clearance at nominal size.",
    ),
    "planter": (
        "I also require the bottom and side wall to have identical thicknesses.",
        "I also need the overall pot height to equal its nominal outside diameter.",
        "At the same time I need the floor to be exactly twice as thick as the wall.",
        "At the same time the side and bottom thicknesses must match exactly.",
    ),
    "plate": (
        "The long and short edges must also measure exactly the same.",
        "Keep the width greater than the specified length as well.",
        "The plate length must also equal twice its width.",
        "The plate must also have a square footprint.",
    ),
    "ring": (
        "At the same time I require zero nominal clearance between the parts.",
        "Make the ring bore exactly half the specified ring OD as well.",
        "The seat wall must also be exactly as thick as the ring is tall.",
        "The seat bore must also be smaller than the ring OD at nominal size.",
    ),
}


def _request(pair):
    if not 0 <= pair < 192:
        raise ValueError("pair outside the benchmark")
    if pair < 96:
        cluster = pair // 2
        spec = _shaft(cluster, pair % 2)
    elif pair < 144:
        cluster = pair // 2
        spec = _planter(cluster - 48, pair % 2)
    elif pair < 168:
        cluster = pair - 72
        spec = _plate(cluster - 72)
    else:
        cluster = pair - 72
        spec = _ring(cluster - 96)
    ops, values, notes = spec
    literals = {key: str(abs(value)) for key, value in values.items()}
    text = " ".join(notes).format_map(literals)
    cues = {
        match.group(1): note.format_map(literals)
        for note in notes
        if (match := _FIELD.search(note))
    }
    return cluster, Program(ops, values), text, cues, literals


def _negative(pair, family, text, cues, literals):
    index, kind = divmod(pair, 3)
    if kind == 0:
        choices = _OMISSIONS[family]
        field, description = choices[index % len(choices)]
        missing = (
            "Ignore the crossed-out {value} mm note. The {name} is still undecided.",
            "The old {value} mm callout is void. I don't yet have the {name}.",
            "No value for the {name} has been set. Disregard the pencilled {value} mm.",
            "Leave the {name} open for now. The earlier figure of {value} mm was withdrawn.",
        )[(index // 3) % 4]
        withdrawn = missing.format(value=literals[field], name=description)
        return "omission", field, text.replace(cues[field], withdrawn)
    options = (_UNSUPPORTED if kind == 1 else _CONFLICTS)[family]
    issue = "unsupported" if kind == 1 else "conflict"
    return issue, None, text + " " + options[index % len(options)]


def records():
    """Return fresh pairs in drawing order, complete brief first."""
    rows = []
    for pair in range(192):
        cluster, target, text, cues, literals = _request(pair)
        family = target.ops[0]
        shared = dict(pair=pair, cluster=cluster, family=family)
        rows.append(dict(**shared, text=text, issue="complete", target=target, missing=None))
        issue, missing, changed = _negative(pair, family, text, cues, literals)
        rows.append(dict(**shared, text=changed, issue=issue, target=None, missing=missing))
    return rows


def omitted_fields():
    """Map only the pairs with a withdrawn measurement to its field."""
    return {row["pair"]: row["missing"] for row in records() if row["issue"] == "omission"}


def swaps():
    """Complete requests whose thickness labels are interchanged."""
    return [(pair, pair + 1) for pair in range(0, 144, 2)]


def spans(pair):
    """Return the exact, case-sensitive source cue for each complete shaft field."""
    if not 0 <= pair < 96:
        raise ValueError("source cues are defined only for shaft pairs")
    return _request(pair)[3]
