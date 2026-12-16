"""Independent synthetic diagnostic for unsupported geometry in familiar language.

Each bracket marks the sole edit, [supported|unsupported]. Both readings use
the same measurements. No examples or templates are loaded from a dataset.
"""

from formacad.data.design_schema import Program


# The two columns request assemblies without and with a spacer, respectively.
_SHAFTS = (
    (
        "make a [cylindrical|stepped] shaft with two flanged bushings in a housing",
        "make a shaft with two flanged bushings in a housing and a [round|square] spacer",
    ),
    (
        "fit two [round|hexagonal] bushings in a housing for a shaft",
        "fit a shaft in a housing with a spacer [between|above] the two bushings",
    ),
    (
        "draw a shaft in a [round|square] housing with flanged bushings",
        "draw a [cylindrical|tapered] shaft with a housing, bushings and a spacer",
    ),
    (
        "use a shaft[| with a keyway] and two flanged bushings in a housing",
        "use a shaft and two [flanged|split flanged] bushings in a housing with a spacer",
    ),
    (
        "i need a [round|square] shaft with a housing and a pair of flanged bushings",
        "i need a shaft, two flanged bushings, a spacer and a [round|hexagonal] housing",
    ),
    (
        "build a shaft with two [cylindrical|tapered] bushings in a housing",
        "build a shaft with two flanged bushings and a spacer [inside|outside] the housing",
    ),
    (
        "design a shaft with two flanged bushings [inside|below] a housing",
        "design a shaft with a housing, two bushings and a [cylindrical|stepped] spacer",
    ),
    (
        "make a shaft with bushings in a housing[| and cut a slot in the housing]",
        "make a shaft[| with threads at both ends], flanged bushings, a spacer and a housing",
    ),
    (
        "draw a [straight|tapered] shaft in a housing with two bushings",
        "draw a shaft in a [cylindrical|split] housing with flanged bushings and a spacer",
    ),
    (
        "fit a housing with two bushings and a shaft[| with a cross hole]",
        "fit two bushings with [round|square] flanges and a spacer in a housing for a shaft",
    ),
    (
        "give me a shaft, a housing and flanged bushings with [round|stepped] bores",
        "give me a shaft, a pair of bushings, a housing and a spacer[| with a keyway]",
    ),
    (
        "create a shaft with bushings in a housing[| and add a groove around the shaft]",
        "create a shaft, bushings and a housing with a spacer [between the bushings|at each end]",
    ),
)
_SHAFT_LABELS = (
    "shaft diameter {diameter} mm, length {length} mm. bushing wall {wall} mm, "
    "barrel height {height} mm, flange thickness {flange} mm. housing span {span} mm, "
    "shell {shell} mm. shared diametral clearance {clearance} mm, tolerance {tolerance} mm.",
    "shaft diameter {diameter} mm and length {length} mm. housing span {span} mm and "
    "shell thickness {shell} mm. bushing wall {wall} mm, barrel height {height} mm "
    "and flange thickness {flange} mm. use diametral clearance {clearance} mm "
    "and tolerance {tolerance} mm per mating diameter.",
    "shaft diameter {diameter} mm, shaft length {length} mm. diametral gap {clearance} mm, "
    "symmetric tolerance {tolerance} mm. housing shell {shell} mm, span {span} mm. "
    "bushing barrel height {height} mm, wall {wall} mm, flange thickness {flange} mm.",
)


def _shafts():
    for index, heads in enumerate(_SHAFTS):
        for spacer, head in enumerate(heads):
            n = 2 * index + spacer
            ops = ("shaft", "bushings", "housing") + (("spacer",) if spacer else ())
            values = dict(
                diameter=round(16.7231 + n, 4),
                length=104 + 3 * n,
                wall=3 + n % 4,
                height=14 + n % 9,
                flange=2.5 + n % 3,
                clearance=(0.25, 0.36, 0.42, 0.54, 0.68)[n % 5],
                tolerance=(0.03, 0.06, 0.04, 0.05)[n % 4],
                span=66 + 2 * n,
                shell=7 + n % 5,
            )
            yield ops, values, head + ". " + _SHAFT_LABELS[n % len(_SHAFT_LABELS)]


# Planter options appear in construction order. Their descriptions can be
# edited in place, so relocating a feature does not add a second instruction.
_PLANTERS = (
    ("make a [cylindrical|tapered] planter", 98.4011, ()),
    ("build a [round|hexagonal] planter", 136.8721, ("saucer",)),
    ("draw a planter[| with feet]", 108.5471, ("spiral",)),
    ("design a planter", 124.3381, ("drain",)),
    ("use a [cylindrical|stepped] planter", 119.6421, ("spiral", "drain")),
    ("create a planter", 142.6251, ("spiral", "saucer")),
    ("make a planter", 172.5081, ("drain", "saucer")),
    ("draw a [round|square] planter", 155.7841, ("spiral", "drain", "saucer")),
    ("build a planter", 110.0531, ("spiral",)),
    ("design a planter[| with a slot in the wall]", 187.6961, ("drain",)),
    ("i need a planter", 135.0371, ("saucer",)),
    ("create a planter", 158.5961, ("spiral", "drain", "saucer")),
)
_PLANTER_LABELS = (
    "diameter {diameter} mm, height {height} mm. wall {wall} mm, floor {floor} mm.",
    "outer diameter {diameter} mm and height {height} mm. use a wall thickness of "
    "{wall} mm and a floor thickness of {floor} mm.",
    "body diameter {diameter} mm, wall {wall} mm, floor {floor} mm. height {height} mm.",
)


def _planters():
    for i, (head, diameter, options) in enumerate(_PLANTERS):
        labels = [head + ".", _PLANTER_LABELS[i % len(_PLANTER_LABELS)]]
        values = dict(diameter=diameter, height=71 + 6 * i, wall=3 + i % 3, floor=6 + i % 4)
        if "spiral" in options:
            where = "[outside|inside]" if i in (5, 8) else "outside"
            labels.append("add {ribs} raised spiral ribs " + where + ". twist {twist} degrees.")
            values.update(ribs=7 + i, twist=28 + 5 * i)
        if "drain" in options:
            where = "[floor|wall]" if i in (3, 11) else "floor"
            labels.append("add {drains} drains through the " + where + ", bore {bore} mm.")
            values.update(drains=3 + i % 5, bore=4 + i % 3)
        if "saucer" in options:
            shape = {6: "[round|square] ", 10: "[round|hexagonal] "}.get(i, "")
            labels.append("include a " + shape + "saucer with radial clearance {clearance} mm.")
            values["clearance"] = 2.5 + i % 3
        yield ("planter", *options), values, " ".join(labels)


_RINGS = (
    (
        "fit a ring with a [round|square] bore in a seat",
        "fit a ring in a [round|hexagonal] seat",
    ),
    (
        "make a ring and a seat[| with a slot in the seat wall]",
        "make a [round|split] ring with a matching seat",
    ),
    (
        "draw a ring and seat with a [straight|tapered] ring bore",
        "draw a ring[| with a keyway] and a matching seat",
    ),
)
_RING_LABELS = (
    "ring outer diameter {diameter} mm, bore {bore} mm, height {height} mm. "
    "seat wall {wall} mm, diametral clearance {clearance} mm, tolerance {tolerance} mm.",
    "ring diameter {diameter} mm, height {height} mm and bore {bore} mm. "
    "use a seat wall of {wall} mm and a diametral gap of {clearance} mm. "
    "tolerance {tolerance} mm per mating diameter.",
    "outer diameter {diameter} mm, ring bore {bore} mm. shared height {height} mm. "
    "diametral clearance {clearance} mm, symmetric tolerance {tolerance} mm. "
    "seat wall thickness {wall} mm.",
)


def _rings():
    for index, heads in enumerate(_RINGS):
        for j, head in enumerate(heads):
            n = 2 * index + j
            values = dict(
                diameter=round(51.8541 + 4 * n, 4),
                bore=27 + n,
                height=12 + n,
                wall=4 + n,
                clearance=(35 + 10 * n) / 100,
                tolerance=0.04,
            )
            yield ("ring", "seat"), values, head + ". " + _RING_LABELS[index]


_PLATES = (
    ("draw a [rectangular|hexagonal] plate", 136.2151, ()),
    ("make a plate[| with a bevel on each edge]", 174.1821, ()),
    ("build a plate", 141.2231, ("drill",)),
    ("draw a plate", 147.7191, ("pocket",)),
    ("make a plate", 175.5081, ("drill", "pocket")),
    ("build a plate", 178.8841, ("drill", "pocket")),
)
_PLATE_LABELS = (
    "length {length} mm, width {width} mm, thickness {thickness} mm.",
    "plate length {length} mm and width {width} mm. use a thickness of {thickness} mm.",
    "set the length to {length} mm, the thickness to {thickness} mm and the width to {width} mm.",
)


def _plates():
    for i, (head, length, options) in enumerate(_PLATES):
        labels = [head + ".", _PLATE_LABELS[i % len(_PLATE_LABELS)]]
        values = dict(length=length, width=75 + 4 * i, thickness=10 + i)
        if "drill" in options:
            holes = {2: "[through|blind]", 4: "[through|countersunk]"}.get(i, "through")
            labels.append(
                "add four " + holes + " holes at the corners, bore {bore} mm, inset {inset} mm."
            )
            values.update(bore=4 + i, inset=12 + i)
        if "pocket" in options:
            pocket = {
                3: "a central pocket on the [top|bottom]",
                4: "a central pocket on the top",
                5: "a pocket [in the center|at each corner]",
            }[i]
            labels.append("cut " + pocket + ", diameter {diameter} mm, depth {depth} mm.")
            values.update(diameter=20 + i, depth=3 + i)
        yield ("plate", *options), values, " ".join(labels)


def records() -> list[dict]:
    """Return fresh interleaved controls and foils with stable zero-based pair indices."""
    rows = []
    for cases in (_shafts, _planters, _rings, _plates):
        for ops, values, template in cases():
            target = Program(ops, values)
            before, edit = template.split("[")
            choices, after = edit.split("]")
            control, foil = choices.split("|")
            pair = len(rows) // 2
            for issue, phrase in (("complete", control), ("unsupported", foil)):
                rows.append(
                    dict(
                        pair=pair,
                        family=ops[0],
                        issue=issue,
                        text=(before + phrase + after).format(**target.values),
                        target=target if issue == "complete" else None,
                    )
                )
    return rows
