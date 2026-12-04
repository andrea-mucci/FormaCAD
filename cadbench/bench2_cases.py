"""Paired operation descriptions authored independently of the Gen-2 training code."""

import re
from .unified_geometry import SIZES
from .hybrid_native import require

# kind, placement origin, x, y, sizes in schema order, optional parent.
LAYOUTS = [
    [("hole", "cc", -37, 16, 7), ("square", "cc", 31, -12, 18)],
    [("slot_x", "lb", 39, 32, 34, 9), ("pocket", "rt", 41, 26, 19, 4)],
    [
        ("boss", "cc", -44, 4, 32, 11),
        ("hole", "cc", 40, 18, 9),
        ("boss_pocket", "cc", 3, -2, 11, 7, 1),
    ],
    [("counterbore", "cc", -42, 13, 7, 15, 4), ("countersink", "cc", 34, -18, 6, 14)],
    [("tilted_x", "cc", 31, 22, 8, -20), ("slot_y", "cc", -35, -10, 38, 9)],
    [
        ("tilted_y", "cc", -46, -13, 6, 24),
        ("square", "rt", 38, 32, 16),
        ("pocket", "cc", 0, 21, 20, 6),
    ],
    [
        ("compound", "cc", 0, -18, 9, 22, -17),
        ("boss", "cc", 48, 23, 24, 8),
        ("boss_hole", "cc", -2, 1, 5, 2),
    ],
    [("bored_boss", "cc", -43, 18, 28, 10, 8), ("recessed_boss", "cc", 36, -9, 30, 15, 12, 8)],
    [("hole", "ccx", 46, 12, 8), ("slot_y", "cc", 0, -10, 36, 8)],
    [("pocket", "ccy", -22, 31, 14, 6), ("counterbore", "cc", 46, 0, 8, 18, 3)],
    [
        ("boss", "ccx", 52, 8, 34, 12),
        ("boss_hole", "cc", 5, -3, 8, 1),
        ("boss_pocket", "cc", -6, 4, 7, 5, 1),
    ],
    [
        ("slot_x", "cc", 0, 28, 49, 10),
        ("hole", "lb", 24, 27, 8),
        ("square", "rb", 27, 24, 15),
        ("pocket", "cc", 0, -19, 19, 7),
    ],
    [
        ("boss", "cc", -53, -4, 30, 8),
        ("boss", "cc", 41, 11, 38, 13),
        ("boss_hole", "cc", 2, 0, 8, 1),
        ("boss_pocket", "cc", -3, 1, 10, 4, 2),
    ],
    [("square", "ccz", 55, 29, 14), ("bored_boss", "cc", 0, 0, 26, 9, 8)],
    [
        ("counterbore", "lt", 31, 28, 6, 14, 5),
        ("slot_y", "cc", 38, 11, 33, 8),
        ("tilted_x", "cc", -9, -20, 7, 26),
    ],
    [
        ("recessed_boss", "cc", -58, 20, 28, 10, 9, 6),
        ("compound", "cc", 36, -22, 6, -17, 23),
        ("hole", "cc", -40, -22, 9),
        ("slot_x", "cc", 24, 22, 29, 7),
        ("square", "cc", 0, -6, 13),
    ],
]
# Use named measurement placeholders so moving a dimension also moves its edit binding.
COMPACT = {
    "hole": "Through hole, diameter {diameter}",
    "square": "Square through opening, side {side}",
    "slot_x": "Horizontal through slot, length {length}, width {width}",
    "slot_y": "Vertical through slot, length {length}, width {width}",
    "pocket": "Blind round pocket, diameter {diameter}, recess depth {recess}",
    "boss": "Round boss, diameter {diameter}, height {height}",
    "counterbore": "Counterbore, through diameter {diameter}, mouth diameter {mouth}, recess depth {recess}",
    "countersink": "Countersink, through diameter {diameter}, mouth diameter {mouth}, included angle 90 degrees",
    "tilted_x": "Through hole, diameter {diameter}, rotate about X by {angle}",
    "tilted_y": "Through hole, diameter {diameter}, rotate about Y by {angle}",
    "compound": "Through hole, diameter {diameter}, rotate about X by {angle} then about Y by {tilt}",
    "bored_boss": "Round boss with through bore, outer diameter {diameter}, height {height}, bore diameter {bore}",
    "recessed_boss": "Round boss with blind recess, outer diameter {diameter}, height {height}, bore diameter {bore}, recess depth {recess}",
    "boss_pocket": "Blind pocket on the {parent} feature, diameter {diameter}, recess depth {recess}",
    "boss_hole": "Through hole on the {parent} feature, diameter {diameter}",
}
PROSE = {
    "hole": "Drill all the way through with a {diameter} diameter bit",
    "square": "Take a square right through the plate with each side measuring {side}",
    "slot_x": "Cut a rounded through slot running left to right, {width} across and {length} long overall",
    "slot_y": "Open a slot through the plate running along Y with rounded ends, overall length {length} and width {width}",
    "pocket": "Leave a flat bottom {recess} below the top in a circular pocket of diameter {diameter}",
    "boss": "Build up a circular pad {height} high with an outside diameter of {diameter}",
    "counterbore": "Give the {diameter} diameter through hole a flat counterbore {recess} deep with an opening diameter of {mouth}",
    "countersink": "Flare the entry to diameter {mouth} with a 90 degree countersink over a through bore of diameter {diameter}",
    "tilted_x": "Start a through bore of diameter {diameter} at the top face and tip its downward axis about global X by {angle}",
    "tilted_y": "Swing the downward drill about Y by {angle} for a diameter {diameter} through hole starting here",
    "compound": "From the top drill through at diameter {diameter} after rotating straight down about fixed X by {angle} and then about fixed Y by {tilt}",
    "bored_boss": "Raise a {height} high boss with outside diameter {diameter} and drill a concentric {bore} diameter hole right through",
    "recessed_boss": "Form a round boss of height {height} and diameter {diameter} with a central blind bore {recess} deep and {bore} in diameter",
    "boss_pocket": "Sink a round pocket {recess} deep into the {parent} feature from its top face, diameter {diameter}",
    "boss_hole": "Drill the {parent} feature and the plate underneath right through at diameter {diameter}",
}


def operation(index, prose):
    params = dict(width=180 + 2 * index, depth=116 + 2 * (index % 5), thickness=12 + index % 4)
    edits = [dict(width=params["width"] + 10)]
    features = []
    clauses = []

    def render(template, n, fields):
        names = []

        def fill(m):
            role = m[1]
            key = fields[role] if n else role
            names.append(key)
            unit = " degrees" if role in ("angle", "tilt") else " mm"
            return str(params[key]) + unit

        clauses.append((re.sub(r"\{(\w+)\}", fill, template), names))

    render(
        "Use a rectangular blank {thickness} thick, {width} wide in X and {depth} deep in Y"
        if prose
        else "Plate width {width}, depth {depth}, thickness {thickness}",
        0,
        None,
    )
    for i, (kind, anchor, x, y, *dims) in enumerate(LAYOUTS[index], 1):
        f = dict(
            kind=kind,
            x_from=dict(c="center", l="left", r="right")[anchor[0]],
            y_from=dict(c="center", b="bottom", t="top")[anchor[1]],
            mirror={"": "none", "x": "x", "y": "y", "z": "both"}[anchor[2:]],
        )
        text = (PROSE if prose else COMPACT)[kind]
        local = kind in ("boss_hole", "boss_pocket")
        if local:
            f["parent"] = dims.pop()
            text = text.replace("{parent}", ("first", "second")[f["parent"] - 1])
        for role, v in zip(("x", "y", *SIZES[kind]), [x, y, *dims], strict=True):
            f[role] = f"f{i}_{role}"
            params[f[role]] = v
        axes = []
        for axis in ("x", "y"):
            ref = f[axis + "_from"]
            a = axis.upper()
            token = "{" + axis + "}"
            if ref == "center":
                axes.append(
                    ("local " if local else "center ") + a + " " + token
                    if not prose
                    else a
                    + " at "
                    + token
                    + (" relative to the boss center" if local else " from plate center")
                )
            else:
                axes.append(
                    token + " in from the " + ref + " edge" if prose else ref + " inset " + token
                )
        if prose:
            axes.reverse()
        if not local:
            axes.append(
                (
                    dict(
                        none="just once",
                        x="also make its reflection across the vertical centerline",
                        y="also put one at the opposite Y coordinate",
                        both="put one in each quadrant by reflection across both centerlines",
                    )
                    if prose
                    else dict(
                        none="single",
                        x="mirror left and right",
                        y="mirror top and bottom",
                        both="mirror both axes",
                    )
                )[f["mirror"]]
            )
        render(", ".join([text, *axes]), i, f)
        driver = f["angle"] if "angle" in f else f[SIZES[kind][0]]
        edits.append({driver: params[driver] + 1})
        features.append(f)
    edits.append({features[-1]["x"]: x + 1})
    if prose and index % 3 == 1:
        clauses.append(clauses.pop(0))
    return dict(
        id=f"operations-{index:02d}-" + ("prose" if prose else "compact"),
        group="prose" if prose else "compact",
        layout=f"layout-{index:02d}",
        prompt=". ".join(s for s, _ in clauses) + ".",
        bindings=[k for _, keys in clauses for k in keys],
        request=dict(parameters=params, features=features, edits=edits),
    )


def operations():
    for i in range(len(LAYOUTS)):
        pair = [operation(i, v) for v in (False, True)]
        require(pair[0]["request"] == pair[1]["request"], "Unequal operation pair")
        yield from pair
