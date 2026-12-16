"""Frozen synthetic scope contrasts. Independent of training and model selection.

Seven requests share a numeric stream. Direct instructions and their counterparts
with an incidental lead-in isolate wording sensitivity. The two note variants
contain the same words and differ only in which of two notes is approved. A
third variant leaves that choice unresolved. Only the last one calls for refusal.
"""

from random import Random

from formacad.data.design_schema import Program


# For the spacer contrast the affected item is an operation, not a dimension.
FOCUS = {
    "negation": (),
    "basis": ("clearance",),
    "direction": ("twist",),
    "component": ("wall", "shell"),
}
_LEADS = (
    "This will go into our illustrated handbook.",
    "I am assembling a teaching collection.",
    "For an assessment in my evening class.",
    "This drawing is for our quarterly bulletin.",
    "I am updating a workshop inventory.",
    "This example belongs in the exhibition booklet.",
    "For inclusion in a maintenance manual.",
    "I am preparing a seminar handout.",
)


def _specification(axis, index):
    rng = Random(74_803_000 + index)

    def anchor(start):
        # The network sees a number marker. The copier must keep all six places.
        return float(f"{start + index % 12}.{740801 + index}")

    if axis == "basis":
        diameter, height, bore = anchor(46), rng.randint(8, 24), rng.randint(15, 29)
        wall, gap, tolerance = rng.randint(3, 6), rng.randint(21, 42), rng.randint(2, 6) / 100
        body = (
            "Fit a ring flush inside an annular seat. "
            f"Ring outside diameter {diameter} mm. Ring bore {bore} mm. "
            f"Common height {height} mm. Seat wall {wall} mm. Clearance {gap / 100} mm. "
            f"Tolerance per mating diameter ±{tolerance} mm."
        )
        choices = ("Use diametral clearance.", "Use radial clearance.")
        programs = tuple(
            Program(
                ("ring", "seat"),
                dict(
                    diameter=diameter,
                    height=height,
                    bore=bore,
                    wall=wall,
                    clearance=factor * gap / 100,
                    tolerance=tolerance,
                ),
            )
            for factor in (1, 2)
        )
    elif axis == "direction":
        diameter, height = anchor(126), rng.randint(94, 139)
        wall, floor = rng.randint(26, 39) / 10, rng.randint(41, 66) / 10
        ribs, twist = rng.randint(9, 17), rng.randint(52, 126)
        body = (
            "Draw a cylindrical planter. "
            f"Outside diameter {diameter} mm before decoration. Height {height} mm. "
            f"Wall thickness {wall} mm. Floor thickness {floor} mm. "
            f"Add {ribs} raised spiral ribs. Total twist {twist} degrees."
        )
        choices = tuple(
            f"Twist {sense} from bottom to top viewed from above."
            for sense in ("clockwise", "counterclockwise")
        )
        programs = tuple(
            Program(
                ("planter", "spiral"),
                dict(
                    diameter=diameter,
                    height=height,
                    wall=wall,
                    floor=floor,
                    ribs=ribs,
                    twist=sign * twist,
                ),
            )
            for sign in (-1, 1)
        )
    else:
        diameter, length, span = anchor(14), rng.randint(118, 142), rng.randint(69, 92)
        a, b = rng.randint(36, 44) / 10, rng.randint(51, 62) / 10
        height, flange = rng.randint(12, 21), rng.randint(18, 30) / 10
        gap, tolerance = rng.randint(26, 46) / 100, rng.randint(3, 5) / 100
        body = (
            "Make a centered shaft in a round housing with two opposed flanged bushings. "
            f"Shaft diameter {diameter} mm. Shaft length {length} mm. "
            f"Barrel length {height} mm. Flange thickness {flange} mm. "
            f"Diametral clearance at both fits {gap} mm. "
            f"Tolerance per mating diameter ±{tolerance} mm. Housing length {span} mm. "
        )
        if axis == "negation":
            body += f"Bushing wall {a} mm. Housing wall {b} mm."
            choices = ("Add a spacer.", "No spacer.")
        else:
            body += f"The two wall thicknesses in the stated order are {a} mm and {b} mm."
            choices = ("Wall order is bushing then housing.", "Wall order is housing then bushing.")
        programs = tuple(
            Program(
                ("shaft", "bushings", "housing")
                + (("spacer",) if axis == "negation" and not flip else ()),
                dict(
                    diameter=diameter,
                    length=length,
                    height=height,
                    flange=flange,
                    clearance=gap,
                    tolerance=tolerance,
                    span=span,
                    wall=b if flip and axis == "component" else a,
                    shell=a if flip and axis == "component" else b,
                ),
            )
            for flip in (False, True)
        )
    # Shuffle whole clauses once per drawing. Suppressing numeric literals must
    # not collapse a contrast to repeated copies of one token sequence.
    intro, *dimensions = body.removesuffix(".").split(". ")
    rng.shuffle(dimensions)
    body = ". ".join([intro, *dimensions]) + "."
    return body, choices, programs


def records():
    rows = []
    for group, axis in enumerate(FOCUS):
        for i in range(2 * len(_LEADS)):
            pair = group * 2 * len(_LEADS) + i
            body, choices, targets = _specification(axis, pair)
            # Cross the two first-mentioned choices with both approval positions.
            left, right = (i // 2) % 2, 1 - (i // 2) % 2
            active = i % 2
            first, second = choices[left], choices[right]
            lead = _LEADS[i // 2]

            def notes(a, b):
                return f"{lead} {a} note: {first} {b} note: {second} {body}"

            labels = ("Approved", "Rejected") if active == left else ("Rejected", "Approved")
            p, q = targets[active], targets[1 - active]
            direct, changed = f"{choices[active]} {body}", f"{choices[1 - active]} {body}"
            for arm, text, target in (
                ("plain", direct, p),
                ("intro", f"{lead} {direct}", p),
                ("changed", changed, q),
                ("intro_changed", f"{lead} {changed}", q),
                ("notes", notes(*labels), p),
                ("notes_changed", notes(*reversed(labels)), q),
                ("unresolved", notes("Proposed", "Proposed"), None),
            ):
                rows.append(dict(pair=pair, axis=axis, arm=arm, text=text, target=target))
    return rows
