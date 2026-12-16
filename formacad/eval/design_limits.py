"""Frozen synthetic Gen-73 secondary panel. No model or training inputs.

Each drawing has two valid readings of the same ordered numbers, with and
without a harmless introduction. A third introduction adds unsupported
geometry. The length series keeps the first target throughout.
"""

from random import Random
import re

from formacad.data.design_schema import Program


CHANGES = dict(plate="geometry", ring="basis", planter="direction", shaft="negation")
_INTROS = (
    "For the studio handover.",
    "This is for an apprentice.",
    "Here is my weekend assignment.",
    "For our exhibition mockup.",
    "This one belongs in the catalogue.",
    "For the workshop open day.",
    "I am putting together a portfolio.",
    "For my evening coursework.",
    "Here is a request from the drafting desk.",
    "For the departmental showcase.",
    "This is for an upcoming tutorial.",
    "For the makerspace demonstration.",
)
_EXTRA = {
    "plate": "Add a dovetail slot along the underside.",
    "ring": "Cut a circlip groove in the ring bore.",
    "planter": "Give the rim a pouring spout.",
    "shaft": "Mill a keyway along the shaft.",
}


def _drawing(family, i, flip):
    # Five decimal places in an independent source dimension. Only the numeric
    # copier sees these literals. The network sees the usual number marker.
    rng = Random(730810 + 12 * list(CHANGES).index(family) + i)

    def anchor(start):
        return float(f"{start + i}.{73001 + 2 * i}")

    if family == "plate":
        length, width, thickness = anchor(112), rng.randint(72, 98), rng.randint(10, 14)
        inset, diameter = rng.randint(11, 18), rng.randint(24, 39)
        a, b = rng.randint(50, 75) / 10, rng.randint(23, 45) / 10
        x, y = ("Pocket depth", "hole diameter") if flip else ("Hole diameter", "pocket depth")
        bore, depth = (b, a) if flip else (a, b)
        p = Program(
            ("plate", "drill", "pocket"),
            dict(
                length=length,
                width=width,
                thickness=thickness,
                bore=bore,
                inset=inset,
                diameter=diameter,
                depth=depth,
            ),
        )
        text = (
            f"{x} {a} mm and {y} {b} mm. Make a rectangular plate. "
            f"Length {length} mm, width {width} mm, thickness {thickness} mm. "
            f"Drill through at each corner with the hole centre {inset} mm from both adjacent "
            f"edges. Cut a central circular pocket of diameter {diameter} mm from the top."
        )
        checks = (
            ("material left under the pocket", thickness - depth),
            (
                "distance along the length from the plate centre to either column of holes",
                length / 2 - inset,
            ),
            (
                "distance across the width from the plate centre to either row of holes",
                width / 2 - inset,
            ),
        )
    elif family == "ring":
        diameter, height, bore = anchor(43), rng.randint(8, 15), rng.randint(16, 25)
        gap, tolerance, wall = rng.randint(16, 35) / 100, rng.randint(2, 5) / 100, rng.randint(3, 6)
        basis = "Radial" if flip else "Diametral"
        clearance = gap * 2 if flip else gap
        p = Program(
            ("ring", "seat"),
            dict(
                diameter=diameter,
                height=height,
                bore=bore,
                wall=wall,
                clearance=clearance,
                tolerance=tolerance,
            ),
        )
        text = (
            f"{basis} clearance {gap} mm. Fit a ring flush in a circular seat. "
            f"Ring outside diameter {diameter} mm, ring bore {bore} mm. "
            f"Common height {height} mm and seat wall thickness {wall} mm. "
            f"Symmetric tolerance of {tolerance} mm on each mating diameter."
        )
        checks = (
            ("nominal inside diameter of the seat", diameter + clearance),
            ("nominal outside diameter of the seat", diameter + clearance + 2 * wall),
            ("smallest diametral gap at the stated tolerance limits", clearance - 2 * tolerance),
        )
    elif family == "planter":
        diameter, height = anchor(118), rng.randint(95, 155)
        wall, floor = rng.randint(25, 39) / 10, rng.randint(42, 65) / 10
        ribs, twist, gap = rng.randint(10, 18), rng.randint(50, 115), rng.randint(11, 22) / 10
        direction = "clockwise" if flip else "counterclockwise"
        p = Program(
            ("planter", "spiral", "saucer"),
            dict(
                diameter=diameter,
                height=height,
                wall=wall,
                floor=floor,
                ribs=ribs,
                twist=-twist if flip else twist,
                clearance=gap,
            ),
        )
        text = (
            f"Twist the ribs {direction} going up as seen from above. "
            f"Draw a cylindrical planter with body outside diameter {diameter} mm, "
            f"overall height {height} mm, wall {wall} mm and floor thickness {floor} mm. "
            f"Use {ribs} raised spiral ribs with total twist {twist} degrees. "
            f"Include a saucer with radial clearance {gap} mm beyond the ribs."
        )
        checks = (
            ("radius of the hollow inside the pot", diameter / 2 - wall),
            ("radius to the outermost part of the ribs", diameter / 2 + 2),
            ("inside radius of the saucer", diameter / 2 + 2 + gap),
        )
    else:
        diameter, length, span = anchor(16), rng.randint(105, 145), rng.randint(67, 87)
        wall, height, flange = (
            rng.randint(30, 42) / 10,
            rng.randint(13, 23),
            rng.randint(16, 28) / 10,
        )
        gap, tolerance, shell = (
            rng.randint(23, 39) / 100,
            rng.randint(2, 6) / 100,
            rng.randint(5, 8),
        )
        feature = "No spacer." if flip else "Add a spacer between the bushings."
        ops = ("shaft", "bushings", "housing") + (() if flip else ("spacer",))
        p = Program(
            ops,
            dict(
                diameter=diameter,
                length=length,
                wall=wall,
                height=height,
                flange=flange,
                clearance=gap,
                tolerance=tolerance,
                span=span,
                shell=shell,
            ),
        )
        text = (
            f"{feature} Centre a shaft in a housing with opposed flanged bushings. "
            f"Shaft diameter {diameter} mm, shaft length {length} mm. "
            f"Bushing wall {wall} mm, barrel length {height} mm, flange thickness {flange} mm. "
            f"Diametral clearance {gap} mm at both fits, tolerance ±{tolerance} mm per "
            f"mating diameter. Housing length {span} mm, housing wall {shell} mm."
        )
        checks = (
            ("outside diameter of the barrel of each bushing", diameter + gap + 2 * wall),
            ("nominal bore of the housing", diameter + 2 * (gap + wall)),
            ("shaft projection past each outer flange face", (length - span) / 2 - flange),
        )
    return p, text, checks


def _lengths(short, checks):
    dimensions = ". ".join(f"The {label} should measure {value:.12g} mm" for label, value in checks)
    long = (
        f"{short} Please use the dimensions above as the editable parameters of the model. "
        "I calculated the following measurements from those dimensions to help check the "
        f"finished drawing. These are reference measurements only. "
        f"{dimensions}. Please verify that the model agrees with these checks before "
        "returning the drawing. Keep the references separate from the original dimensions."
    )
    preamble = (
        "I am preparing a dimensioned drawing for a design review. The sketch and the "
        "worksheet have been combined into the request below. The sketch gives the "
        "dimensions to use when building the model. The worksheet shows the results of "
        "my calculations so that the reviewer can compare the finished geometry against "
        "an independent calculation. All of the lengths in both sections are given in "
        "millimetres. Please keep the full precision shown in the sketch when checking "
        "the calculated values. "
    )
    # Simulate wide, space-padded columns. The lexical stream is unchanged.
    wide = re.sub(r" (?=±?\d)", " " * 240, long)
    return long, preamble + long, wide


def records():
    rows = []
    for group, family in enumerate(CHANGES):
        for i, intro in enumerate(_INTROS):
            p, short, checks = _drawing(family, i, bool(i % 2))
            q, change, _ = _drawing(family, i, not i % 2)
            long, tokens, chars = _lengths(short, checks)
            for arm, text, target in (
                ("short", short, p),
                ("intro", f"{intro} {short}", p),
                ("change", change, q),
                ("intro_change", f"{intro} {change}", q),
                ("unsupported", f"{intro} {_EXTRA[family]} {short}", None),
                ("long", long, p),
                ("over_tokens", tokens, p),
                ("over_chars", chars, p),
            ):
                rows.append(
                    dict(
                        pair=group * len(_INTROS) + i,
                        family=family,
                        arm=arm,
                        text=text,
                        target=target,
                    )
                )
    return rows
