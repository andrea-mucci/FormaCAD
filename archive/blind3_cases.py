"""Authored comparison layouts. Exclude this module and all its wording from training."""

from .unified_geometry import SIZES

NAMES = {
    "hole": "Through hole",
    "boss": "Round boss",
    "square": "Square through opening",
    "slot_x": "Horizontal through slot",
    "slot_y": "Vertical through slot",
    "pocket": "Blind round pocket",
    "counterbore": "Counterbore",
}
FIELDS = {"mouth": "mouth diameter", "recess": "recess depth"}

# Each authored layout gives the actual nominal sizes, explicit driver perturbations,
# a typed reference, paired English formulations and a deliberately invalid request.
DATA = [
    (
        (132, 84, 9),
        [("hole", -39, 17, 8), ("square", 27, 14, 11), ("hole", -6, -21, 6)],
        {"f1_x": -33, "f2_x": 23},
        [("f3_x", 0, ("f1_x", 0.5), ("f2_x", 0.5))],
        "Set feature 3 x to the average of feature 1 x and feature 2 x.",
        "Keep feature 3 x halfway between feature 1 x and feature 2 x whenever either moves.",
        "Set feature 3 x to the average of feature 1 x and feature 9 x.",
        "missing source",
        (", then a ", " and a ", ", followed by a "),
    ),
    (
        (154, 92, 12),
        [("boss", 42, 19, 24, 9), ("pocket", -26, 13, 17, 4), ("square", 8, -22, 13)],
        {"f1_height": 11, "f2_recess": 5},
        [("f3_side", 0, ("f1_height", 1), ("f2_recess", 1))],
        "Set feature 3 side to the sum of feature 1 height and feature 2 recess.",
        "For the side of feature 3, add the height of feature 1 to the recess depth of feature 2.",
        "Set feature 3 side to the sum of feature 1 height and feature 2 recess plus 2 mm.",
        "conflicts with nominal size",
        (" with a ", ", a ", " and a "),
    ),
    (
        (143, 103, 14),
        [("slot_y", -29, -18, 31, 7), ("hole", 41, 0, 9), ("pocket", -4, 28, 16, 7)],
        {"thickness": 16, "f1_width": 6},
        [("f3_recess", 0, ("thickness", 1), ("f1_width", -1))],
        "Set feature 3 recess to plate thickness minus feature 1 width.",
        "The depth of feature 3 should always be the plate thickness less the width of feature 1.",
        "Set feature 3 recess to plate thickness minus feature 3 recess.",
        "self reference with matching nominal value",
        (" and cut a ", ", drill a ", ", then add a "),
    ),
    (
        (178, 104, 10),
        [("square", 59, -22, 16), ("boss", -46, -20, 32, 10), ("slot_x", 4, 29, 33, 9)],
        {"f1_side": 20, "f2_height": 12},
        [("f3_width", 1, ("f1_side", 0.25), ("f2_height", 0.4))],
        "Set feature 3 width to 0.25 times feature 1 side plus 0.4 times feature 2 height plus 1 mm.",
        "Make feature 3 width a quarter of feature 1 side plus 0.4 times feature 2 height, with another 1 mm added.",
        "Set feature 3 width to 0.25 times feature 1 side plus 0.4 times feature 2 height plus 1 degree.",
        "wrong units",
        ("; add a ", "; add a ", "; finish with a "),
    ),
    (
        (126, 118, 16),
        [("hole", -37, 30, 5), ("pocket", 22, -18, 14, 6), ("counterbore", 19, 12, 7, 18, 4)],
        {"f1_y": 26, "f2_y": -12},
        [("f3_y", 0, ("f1_y", 1), ("f2_y", 1))],
        "Set feature 3 y to the sum of feature 1 y and feature 2 y.",
        "I want feature 3 y to track feature 1 y plus feature 2 y.",
        "Set feature 3 y to the sum of feature 1 y and feature 2 y. Set feature 3 y to 2 times feature 1 y minus 48 mm.",
        "incompatible dependencies with the same starting coordinate",
        ("\n", "\n", "\n"),
    ),
    (
        (161, 95, 11),
        [("boss", 48, -12, 19, 7), ("boss", -22, 23, 27, 15), ("hole", -17, -24, 13)],
        {"f1_height": 9, "f2_height": 13},
        [("f3_diameter", 2, ("f1_height", 0.5), ("f2_height", 0.5))],
        "Set feature 3 diameter to the mean of feature 1 height and feature 2 height plus 2 mm.",
        "Keep the diameter of feature 3 at the average of the first feature height and the second feature height, plus 2 mm.",
        "Set feature 3 diameter to the mean of feature 1 height and feature 2 height plus or minus 2 mm.",
        "no unique dependency",
        (", put in a ", " along with a ", " and finally a "),
    ),
    (
        (193, 122, 13),
        [
            ("pocket", 58, 25, 20, 8),
            ("slot_x", -40, -29, 35, 10),
            ("square", 17, -29, 15),
            ("hole", -48, 27, 9),
        ],
        {"f1_diameter": 22, "f2_width": 12, "thickness": 15},
        [
            ("f3_side", 0, ("f1_diameter", 0.5), ("f2_width", 0.5)),
            ("f4_diameter", 7, ("f3_side", 1), ("thickness", -1)),
        ],
        "Set feature 3 side to the average of feature 1 diameter and feature 2 width. Set feature 4 diameter to feature 3 side minus plate thickness plus 7 mm.",
        "Make feature 3 side the average of feature 1 diameter and feature 2 width. For feature 4 diameter use feature 3 side minus plate thickness, then add 7 mm.",
        "Set feature 3 side to the average of feature 1 diameter and feature 2 width. Set feature 4 diameter to feature 3 side minus plate thickness plus 7 mm only if the plate thickness exceeds 12 mm, otherwise leave it fixed.",
        "conditional dependency outside the language",
        (" with a ", " plus a ", ", a ", " and a "),
    ),
    (
        (184, 111, 15),
        [
            ("hole", -55, 23, 10),
            ("square", 56, -26, 12),
            ("boss", 27, 28, 26, 8),
            ("slot_y", -8, -17, 30, 11),
        ],
        {"f1_diameter": 12, "f2_side": 14, "f3_height": 10},
        [("f4_length", 0, ("f1_diameter", 1), ("f2_side", 1), ("f3_height", 1))],
        "Set feature 4 length to feature 1 diameter plus feature 2 side plus feature 3 height.",
        "The length of feature 4 should be the total of feature 1 diameter, feature 2 side and feature 3 height.",
        "Set feature 4 length to feature 1 diameter plus feature 2 side plus feature 3 height or keep it fixed if that looks better.",
        "ambiguous fixed or driven",
        (", then a ", " then a ", " then a ", " then a "),
    ),
]


def expected(index, p):
    """Independent arithmetic, including propagation through a second link."""
    if index == 0:
        return dict(f3_x=(p["f1_x"] + p["f2_x"]) / 2)
    if index == 1:
        return dict(f3_side=p["f1_height"] + p["f2_recess"])
    if index == 2:
        return dict(f3_recess=p["thickness"] - p["f1_width"])
    if index == 3:
        return dict(f3_width=p["f1_side"] / 4 + 2 * p["f2_height"] / 5 + 1)
    if index == 4:
        return dict(f3_y=p["f1_y"] + p["f2_y"])
    if index == 5:
        return dict(f3_diameter=(p["f1_height"] + p["f2_height"] + 4) / 2)
    if index == 6:
        side = (p["f1_diameter"] + p["f2_width"]) / 2
        return dict(f3_side=side, f4_diameter=side + 7 - p["thickness"])
    if index == 7:
        return dict(f4_length=p["f1_diameter"] + p["f2_side"] + p["f3_height"])
    raise IndexError(index)


def cases():
    for i, (
        stock,
        operations,
        changes,
        links,
        control,
        spoken,
        invalid,
        reason,
        joins,
    ) in enumerate(DATA):
        w, d, t = stock
        plate = f"Plate width {w} mm, depth {d} mm, thickness {t} mm"
        p = dict(width=w, depth=d, thickness=t)
        features = []
        sentences = []
        for j, (kind, x, y, *dims) in enumerate(operations, 1):
            f = dict(kind=kind, x_from="center", y_from="center", mirror="none")
            parts = [NAMES[kind], "single", f"center X {x} mm", f"center Y {y} mm"]
            for field, value in zip(("x", "y", *SIZES[kind]), (x, y, *dims), strict=True):
                f[field] = f"f{j}_{field}"
                p[f[field]] = value
                if field not in ("x", "y"):
                    label = (
                        "through diameter"
                        if kind == "counterbore" and field == "diameter"
                        else FIELDS.get(field, field)
                    )
                    parts.append(f"{label} {value} mm")
            features.append(f)
            sentences.append(", ".join(parts))
        compact = ". ".join([plate, *sentences])
        joined = plate + "".join(
            s + a[0].lower() + a[1:] for s, a in zip(joins, sentences, strict=True)
        )
        relations = {}
        nominal = expected(i, p)
        for name, offset, *terms in links:
            if nominal[name] != p.pop(name):
                raise ValueError("Wrong nominal relationship")
            relations[name] = dict(offset=offset, terms=[dict(source=k, scale=v) for k, v in terms])
        request = dict(
            parameters=p,
            features=features,
            relations=relations,
            edits=[{k: v} for k, v in changes.items()],
        )
        for group, body, commands in [
            ("control", compact, control),
            ("joined", joined, control),
            ("conversational", compact, spoken),
            ("mixed", joined, spoken),
            ("negative", compact, invalid),
        ]:
            yield dict(
                id=f"blind-{i}-{group}",
                group=group,
                layout=i,
                prompt=body + ". " + commands,
                target=None if group == "negative" else request,
                reason=reason if group == "negative" else None,
            )
