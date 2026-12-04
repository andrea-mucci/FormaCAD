"""Frozen AI-written layouts and templated wording variants for four to six features."""

from .wording7 import reference

LAYOUTS = [
    [
        ("boss", -57, 8, 18, 5),
        ("hole", -16, "f1_y", 10),
        ("rectangle", 19, "-f2_y", 22, 13),
        ("pocket", 59, 3, "f1_diameter", 4),
    ],
    [
        ("rectangle", -51, -4, 19, 12),
        ("pocket", -17, 3, 17, 4),
        ("pocket", 17, "-f2_y", 13, "f2_recess"),
        ("rectangle", 51, "f1_y", "f1_length", 16),
    ],
    [
        ("hole", -61, 6, 9),
        ("boss", -22, 1, 15, 6),
        ("boss", 22, "f1_y", "f2_diameter", "f2_height"),
        ("hole", 61, "-f1_y", "f1_diameter"),
    ],
    [
        ("pocket", -72, 6, 16, 3),
        ("hole", -34, -4, 11),
        ("rectangle", 0, "f2_y", 18, 15),
        ("boss", 35, "-f3_y", "f1_diameter", 5),
        ("pocket", 71, "f4_y", "f2_diameter", "f1_recess"),
    ],
    [
        ("rectangle", -70, -6, 20, 13),
        ("rectangle", -36, 9, 16, 14),
        ("hole", 1, "f1_y", 10),
        ("rectangle", 37, "f2_y", "f1_length", "f2_width"),
        ("boss", 73, "-f3_y", 18, 7),
    ],
    [
        ("boss", -74, -8, 17, 4),
        ("pocket", -37, 4, 15, 5),
        ("hole", 0, "-f2_y", 8),
        ("pocket", 37, "f1_y", "f2_diameter", "f2_recess"),
        ("boss", 74, "f3_y", "f1_diameter", "f1_height"),
    ],
    [
        ("hole", -88, -5, 8),
        ("rectangle", -54, 5, 17, 12),
        ("pocket", -19, 7, 19, 4),
        ("boss", 19, "f2_y", "f3_diameter", 6),
        ("hole", 54, "-f4_y", "f1_diameter"),
        ("rectangle", 88, "f5_y", "f2_length", "f2_width"),
    ],
    [
        ("pocket", -90, 7, 14, 3),
        ("pocket", -53, 6, 17, 5),
        ("pocket", -18, "-f2_y", 12, "f1_recess"),
        ("pocket", 18, "f1_y", "f3_diameter", "f2_recess"),
        ("pocket", 53, "f4_y", "f2_diameter", 4),
        ("pocket", 90, "-f5_y", "f1_diameter", "f3_recess"),
    ],
    [
        ("boss", -89, 4, 16, 5),
        ("hole", -55, -7, 10),
        ("rectangle", -18, "f2_y", 21, 13),
        ("rectangle", 18, "-f3_y", "f3_length", 16),
        ("hole", 55, "f4_y", "f2_diameter"),
        ("boss", 89, "-f1_y", "f1_diameter", "f1_height"),
    ],
]
FIELDS = {
    "rectangle": ["length", "width"],
    "hole": ["diameter"],
    "boss": ["diameter", "height"],
    "pocket": ["diameter", "depth"],
}


def phrase(name, value):
    if isinstance(value, str):
        sign = "opposite of" if value.startswith("-") else "same as"
        return f"{name} {sign} feature {value.split('_')[0][-1]}"
    return f"{name} {value}"


def inputs():
    for i, layout in enumerate(LAYOUTS, 1):
        q = reference(layout)
        q["parameters"].update(width=220 + i, depth=80 + i, thickness=12)
        prefix = f"Plate {220 + i} x {80 + i} x 12 mm. "
        labelled = []
        deferred = []
        later = []
        prose = []
        for j, (kind, x, y, *sizes) in enumerate(layout, 1):
            noun = "window" if kind == "rectangle" else kind
            fields = [phrase(k, v) for k, v in zip(FIELDS[kind], sizes, strict=True)]
            xy = [phrase("X", x), phrase("Y", y)]
            labelled.append(noun.title() + " " + " ".join(xy + fields) + ".")
            deferred.append(noun.title() + " " + " ".join(xy + fields[:-1]) + ".")
            later.append(f"Set feature {j} {fields[-1]}.")
            prose.append(f"Add a {noun} with " + ", ".join(fields) + f" at X {x}, {xy[1]}.")
        for style, parts in [
            ("labelled", labelled),
            ("deferred", deferred + later[::-1]),
            ("prose", prose),
            ("missing", deferred + later[:-1]),
            (
                "collision",
                labelled[:1]
                + [
                    labelled[1].replace(
                        phrase("X", layout[1][1]) + " " + phrase("Y", layout[1][2]),
                        phrase("X", layout[0][1]) + " " + phrase("Y", layout[0][2]),
                        1,
                    )
                ]
                + labelled[2:],
            ),
        ]:
            yield dict(
                layout=i,
                features=len(layout),
                suite="long_" + style,
                text=prefix + " ".join(parts),
                request=q if style in ("labelled", "deferred", "prose") else None,
            )
