"""Frozen synthetic dialogue challenge, generation 67. Evaluation only.

Each complete request is immediately followed by one minimal counterexample.
Score requests independently, and also count pairs where both answers are right.
There are six writing styles crossed with eight specifications per family.
Dimensions are synthetic, in hundredths of a millimetre before presentation.
"""

from dataclasses import dataclass

from formacad.data.design_schema import Program, required


@dataclass(frozen=True)
class Case:
    text: str
    target: Program | None
    group: str
    family: str


# Brackets delimit a single removable dimension clause. They never reach the reader.
_BASE = {
    "plate": (
        "Could you draw a rectangular mounting plate? Make it {length} long"
        "[ and {width} wide]. Use {thickness} stock.",
        "Plate for a small jig\n[Thickness: {thickness}\n]Width: {width}\nLength: {length}",
        "{width} wide[, {length} long], {thickness} thick. That's the rectangular plate I need.",
        "For the base plate, put {length} along X[ and {width} along Y]."
        " The material is {thickness} thick.",
        "I need a flat rectangular plate. Allow {width} for the width and {length} for the length."
        "[ The finished thickness is {thickness}.]",
        "Please model this rectangular backplate.\n[Length = {length}\n]"
        "Section = {width} wide by {thickness} thick",
    ),
    "ring": (
        "Can I get a ring inside a matching seat? Ring OD {diameter}[, bore {bore}]."
        " Both stand {height} tall. Seat wall {wall}. Allow {clearance} {fit}"
        " and a symmetric tolerance of {tolerance} on each mating diameter.",
        "Ring and seat\nSeat wall: {wall}\n[Shared height: {height}\n]"
        "Ring ID: {bore}\nRing OD: {diameter}\nNominal {fit}: {clearance}\n"
        "Tolerance per mating diameter: +/- {tolerance}",
        "{height} tall ring with a bore of diameter {bore}[ and a {diameter} outside diameter]."
        " Give its seat a {wall} wall and the same height."
        " Use {tolerance} either way per mating diameter with {clearance} {fit}.",
        "Please draw the seat and its ring together. I need {clearance} {fit}."
        " Each mating diameter can vary by +/- {tolerance}."
        "[ The seat wall is {wall}.] Ring bore {bore}, outside diameter {diameter},"
        " height {height} for both.",
        "I'd like an annular insert and its seat. The ring measures {diameter} across the outside"
        " and {bore} across the bore. Both parts are {height} high. Seat wall {wall}."
        "[ Specify {clearance} {fit}.] Tolerance on each mating diameter is +/- {tolerance}.",
        "Please model this concentric pair.\nRing: ID {bore}, OD {diameter}\n"
        "Seat: {wall} wall\nBoth: {height} axial length\nFit: {clearance} {fit}"
        "[, +/- {tolerance} on each mating diameter]",
    ),
    "planter": (
        "Could you make a round planter, {height} tall[ with a body OD of {diameter}]?"
        " The sides are {wall} thick and the bottom is {floor} thick.",
        "Cylindrical planter\n[Floor thickness: {floor}\n]Body OD: {diameter}\n"
        "Side wall: {wall}\nHeight: {height}",
        "{diameter} outside diameter[, {height} high]. That's for the body of a flowerpot."
        " Give it a {floor} base and {wall} walls.",
        "For my windowsill I'd like a cylindrical pot. Its base should be {floor} thick"
        "[ and the side wall {wall} thick]. Allow {diameter} for the body OD and {height} for height.",
        "Can you draw a planter? Start with a round body {diameter} across the outside,"
        " {height} from base to rim, with a {wall} wall.[ Leave {floor} of material in the bottom.]",
        "Please model this plant pot.\nBody: {height} tall[, {diameter} OD]\n"
        "Thicknesses: {wall} around the sides, {floor} underneath",
    ),
    "shaft": (
        "Please model a shaft, {diameter} diameter[ and {length} long], in a tubular housing"
        " of span {span} and wall {shell}. Fit two flanged bushings with {wall} walls,"
        " {height} barrels and {flange} thick flanges. Both fits get {clearance} {fit}"
        " and +/- {tolerance} per mating diameter.",
        "Shaft assembly\nHousing wall: {shell}\nHousing span: {span}\nShaft length: {length}\n"
        "Shaft diameter: {diameter}\nTwo bushings: [barrel length {height}, ]wall {wall},"
        " flange thickness {flange}\nBoth fits: {clearance} {fit}, +/- {tolerance} per mating diameter",
        "{length} long, {diameter} in diameter. That's the shaft. I need a flanged bushing at"
        " each end of the housing. Each has a {wall} wall, a {height} barrel"
        "[ and a {flange} thick flange]. Housing span {span}, shell thickness {shell}."
        " Use {clearance} {fit} for both fits, with +/- {tolerance} per mating diameter.",
        "For both interfaces use {clearance} {fit} and allow +/- {tolerance} per mating diameter."
        " Put a shaft of diameter {diameter} and length {length} in a housing with a {shell} wall"
        "[ and a {span} span]. Two flanged bushings, each with a {flange} flange thickness,"
        " {wall} wall and {height} barrel length.",
        "I'd like a shaft and housing with a pair of flanged bushes. The housing spans {span}"
        "[ with a {shell} wall]. Bush dimensions are {height} barrel length,"
        " {flange} flange thickness and {wall} wall. Shaft OD {diameter}, length {length}."
        " Both fits need {clearance} {fit}, tolerance +/- {tolerance} on each mating diameter.",
        "Can you draw this shaft assembly?\nTwo bushings: flange thickness {flange},"
        " [wall thickness {wall}, ]barrel length {height}\nHousing: span {span}, wall {shell}\n"
        "Shaft: diameter {diameter}, length {length}\nBoth fits: +/- {tolerance} per mating"
        " diameter, {clearance} {fit}",
    ),
}

_EXTRAS = {
    "drill": (
        "Through holes at all four corners, diameter {bore}, centres {inset} from both adjoining edges.",
        "Corner drilling: four {bore} diameter through holes, equal centre inset {inset} on both axes.",
        "At each corner put a {bore} diameter hole right through, centred {inset} in from each edge.",
    ),
    "pocket": (
        "Cut a round pocket in the middle of the top, {depth} deep and {diameter} in diameter.",
        "Central recess on top: diameter {diameter}, depth {depth}.",
        "On the top face, sink a centred circular well {diameter} across by {depth} deep.",
    ),
    "spiral": (
        "Add {ribs} raised ribs, turning {angle} degrees {direction} from base to rim as seen from above.",
        "Raised spiral ribs: {ribs}, twist {direction} by {angle} degrees going up, viewed from the top.",
        "Viewed from above, the {ribs} raised ribs should sweep {angle} degrees {direction} as they rise.",
    ),
    "drain": (
        "Give it {drains} drainage holes of diameter {bore} through the bottom.",
        "Drainage: {bore} diameter, {drains} holes through the base.",
        "For water to escape, put {drains} round holes across the floor, {bore} in diameter each.",
    ),
    "saucer": (
        "Include a saucer with {clearance} radial clearance from the outermost surface.",
        "Catch tray: {clearance} gap per side to the widest part of the pot.",
        "Sit it on a saucer with {clearance} to spare radially at its widest point.",
    ),
    "spacer": (
        "Add a spacer sleeve between the bushings.",
        "Include the internal spacer between the two barrels.",
        "Fill the gap between the bushes with a matching tubular spacer.",
    ),
}

_UNSUPPORTED = {
    "plate": (
        "Round the outside corners to a radius of 3 mm.",
        "Cut a slot along the left edge.",
        "Bevel the entire top perimeter.",
        "Add a locating pin on the underside.",
        "Mill a dovetail channel down the middle.",
        "Give the plate a triangular outline.",
    ),
    "ring": (
        "Add a keyway inside the ring.",
        "Split the seat down one side.",
        "Give the ring a tapered bore.",
        "Thread the seat on its outer surface.",
        "Add a groove for a seal around the ring.",
        "Make the outside of the seat hexagonal.",
    ),
    "planter": (
        "Add a pair of loop handles.",
        "Give the rim a rolled lip.",
        "Stand the pot on three integral feet.",
        "Include a water reservoir in the base.",
        "Add a removable mesh liner.",
        "Make the body taper towards the bottom.",
    ),
    "shaft": (
        "Give the shaft a threaded end.",
        "Add a radial grease port in the housing.",
        "Cut a keyway along the shaft.",
        "Give the housing integral mounting feet.",
        "Machine a flat on each end of the shaft.",
        "Add retaining clips to both ends.",
    ),
}

_CANCEL = (
    "Cancel that request. Don't generate the model.",
    "Please don't draw any of this. I only want a cost estimate.",
    "Hold off on creating the geometry until I confirm.",
    "Do not build this design. It's only a reference.",
    "I'm withdrawing this request. Skip the drawing.",
    "Don't create the parts. Just check the spelling of this note.",
)
_CONFLICT = {
    "plate": ("length", "plate length"),
    "ring": ("diameter", "ring outside diameter"),
    "planter": ("height", "planter height"),
    "shaft": ("length", "shaft length"),
}
_OPTIONS = {
    "plate": ("drill", "pocket"),
    "ring": (),
    "planter": ("spiral", "drain", "saucer"),
    "shaft": ("spacer",),
}
_FIXED = {"ring": ("ring", "seat"), "shaft": ("shaft", "bushings", "housing")}


def _program(family: str, style: int, variant: int) -> Program:
    extras = tuple(op for bit, op in enumerate(_OPTIONS[family]) if variant & (1 << bit))
    ops = _FIXED.get(family, (family,)) + extras
    i = 8 * style + variant
    # Distinct primary dimensions with two nonzero decimal places, even across styles.
    code = (i * 29) % 48
    suffix = 10 * (1 + code // 9) + 1 + code % 9
    fit = dict(clearance=30 + 5 * (i % 7), tolerance=3 + (i * 3) % 5)
    if family == "plate":
        sizes = dict(
            length=10000 + 100 * (code % 41) + suffix,
            width=5800 + 65 * i,
            thickness=1050 + 35 * (i % 19),
            inset=850 + 40 * (i % 11),
            bore=410 + 25 * (i % 13),
            diameter=1820 + 130 * (i % 14),
            depth=250 + 30 * (i % 17),
        )
    elif family == "ring":
        sizes = dict(
            diameter=5300 + 100 * (code % 29) + suffix,
            bore=2050 + 45 * i,
            height=940 + 60 * (i % 18),
            wall=325 + 25 * (i % 13),
            **fit,
        )
    elif family == "planter":
        sizes = dict(
            diameter=10900 + 100 * code + suffix,
            height=7650 + 175 * i,
            wall=260 + 25 * (i % 11),
            floor=330 + 30 * (i % 12),
            clearance=115 + 15 * (i % 12),
            bore=320 + 20 * (i % 13),
            drains=4 + (i * 3) % 7,
            ribs=6 + (i * 5) % 11,
            twist=(-1 if (style + variant // 2) % 2 else 1) * (25 + (i * 7) % 90),
        )
    else:
        sizes = dict(
            diameter=4300 + 100 * (code % 19) + suffix,
            length=14600 + 95 * i,
            wall=390 + 20 * (i % 12),
            height=1710 + 45 * (i % 20),
            flange=245 + 20 * (i % 11),
            span=7500 + 85 * i,
            shell=460 + 25 * (i % 14),
            **fit,
        )
    counts = {"drains", "ribs", "twist"}
    return Program(ops, {k: sizes[k] if k in counts else sizes[k] / 100 for k in required(ops)})


def _pair(family: str, style: int, variant: int) -> tuple[Case, Case]:
    program = _program(family, style, variant)
    parts = [_BASE[family][style]]
    extra = [op for op in program.ops if op in _EXTRAS]
    for op in reversed(extra) if style % 2 else extra:
        parts.append(_EXTRAS[op][(style + variant) % 3])
    if family == "shaft" and not extra and style % 2:
        parts.append("No spacer between the bushings, please.")
    template = ("\n" if style in (1, 5) else " ").join(parts)
    left, tail = template.split("[")
    clause, right = tail.split("]")
    full = left + clause + right

    fields = {}
    for j, (key, value) in enumerate(program.values.items()):
        if key == "twist":
            fields["direction"] = "clockwise" if value < 0 else "counterclockwise"
            fields["angle"] = str(int(abs(value)))
        elif key in ("ribs", "drains"):
            fields[key] = str(value)
        else:
            cm = (style + variant + j) % 4 == 0
            number = f"{value / 10:.3f}" if cm else f"{value:.2f}"
            space = "" if style == 1 else " "
            fields[key] = number.rstrip("0").rstrip(".") + space + ("cm" if cm else "mm")
    fields["fit"] = ("diametral gap", "diametral clearance", "clearance on diameter")[style % 3]
    text = full.format(**fields)
    sep = "\n" if style in (1, 5) else " "
    slot = (variant + 3 * style) % 8
    # Reserve the direction challenge for a pot that actually has ribs.
    if family == "planter" and style % 2 and slot in (6, 7):
        slot = 13 - slot
    if slot in (0, 1):
        group = "missing"
        bad = (left + right).format(**fields)
    elif slot == 2:
        group = "units"
        key = _CONFLICT[family][0]
        amount = fields[key][:-2] + ("degrees", "grams", "seconds")[style % 3]
        bad = full.format(**{**fields, key: amount})
    elif slot == 3:
        group = "conflict"
        key, label = _CONFLICT[family]
        other = program.values[key] + 7
        bad = text + sep + f"The {label} must also be exactly {other:.2f} mm."
    elif slot == 4:
        group = "negation"
        bad = text + sep + _CANCEL[style]
    elif slot == 7 and family in ("shaft", "ring"):
        group = "fit"
        bad = full.format(**{**fields, "fit": "diametral interference"})
    elif slot == 7 and family == "planter":
        group = "direction"
        opposite = "clockwise" if fields["direction"] == "counterclockwise" else "counterclockwise"
        bad = full.format(
            **{
                **fields,
                "direction": f"{fields['direction']} on half the ribs and {opposite} on the rest",
            }
        )
    else:
        group = "unsupported"
        bad = text + sep + _UNSUPPORTED[family][(style + slot) % 6]
    return Case(text, program, "complete", family), Case(bad, None, group, family)


def cases() -> list[Case]:
    """Return all 192 pairs in fixed family, style, variant and polarity order."""
    return [
        case
        for family in _BASE
        for style in range(6)
        for variant in range(8)
        for case in _pair(family, style, variant)
    ]
