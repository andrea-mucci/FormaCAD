"""AI-written stress cases fixed before either model was run. No training templates used."""

PLATE = "Plate width 174 mm, depth 132 mm, thickness 11 mm. "
RECT = "Rectangular through opening, X 34 mm, Y -24 mm, length 17 mm, width 9 mm."
LINE = " Repeat feature 1 along X, 3 instances, pitch -32 mm."
GRID = " Repeat feature 1 in 2 columns and 3 rows with X pitch -37 mm and Y pitch 23 mm."
TOP = " Chamfer the top outside rim by 1.6 mm."
BOTTOM = " Fillet the bottom perimeter to radius 2 mm."
VERT = " Fillet the vertical corners to radius 3 mm."


def cases():
    explicit = [
        (
            "window",
            "Cut a rectangular window all the way through at X 34 mm, Y -24 mm, length 17 mm, width 9 mm.",
            RECT,
        ),
        ("reordered", "Rectangular cutout, width 9 mm, length 1.7 cm, Y -24 mm, X 34 mm.", RECT),
        (
            "line",
            RECT + " Make a row from feature 1 along X, 3 positions altogether with pitch -32 mm.",
            RECT + LINE,
        ),
        (
            "grid",
            RECT + " Array feature 1 in 2 columns and 3 rows, X pitch -37 mm, Y pitch 23 mm.",
            RECT + GRID,
        ),
        ("underside", RECT + " Give the underside outer perimeter a 2 mm fillet.", RECT + BOTTOM),
        ("bevel", RECT + " Bevel the outside top rim with a setback of 1.6 mm.", RECT + TOP),
        (
            "corners",
            RECT + LINE + " Round off all four exterior vertical corners, radius 3 mm.",
            RECT + LINE + VERT,
        ),
        (
            "mixed",
            "Make a rectangular through cut, center Y -24 mm, center X 34 mm, width 9 mm, length 17 mm."
            + GRID
            + " Put a 1.6 mm chamfer around the upper outer rim.",
            RECT + GRID + TOP,
        ),
    ]
    ask = [
        (
            "treatment",
            RECT + " Fillet or chamfer the top outside rim by 2 mm.",
            RECT + " Fillet the top outside rim by 2 mm.",
            RECT + " Chamfer the top outside rim by 2 mm.",
        ),
        (
            "side",
            RECT + " Chamfer the top or bottom outside rim by 1.6 mm.",
            RECT + TOP,
            RECT + TOP.replace("top", "bottom"),
        ),
        (
            "size",
            RECT + " Fillet the bottom perimeter to radius 2 or 3 mm.",
            RECT + BOTTOM,
            RECT + BOTTOM.replace("2 mm", "3 mm"),
        ),
        (
            "pitch",
            RECT + " Repeat feature 1 along X, 3 instances, pitch -32 mm or -38 mm.",
            RECT + LINE,
            RECT + LINE.replace("-32", "-38"),
        ),
        (
            "axis",
            RECT + " Repeat feature 1 along X or Y, 2 instances, pitch 23 mm.",
            *[RECT + f" Repeat feature 1 along {a}, 2 instances, pitch 23 mm." for a in "XY"],
        ),
    ]
    reject = [
        ("stock_escape", RECT.replace("34 mm", "86 mm")),
        ("overlap", RECT + LINE.replace("-32", "-8")),
        ("grid_escape", RECT + GRID.replace("23 mm", "54 mm")),
        ("deep_bevel", RECT + TOP.replace("1.6", "14")),
        ("zero_pitch", RECT + " Repeat feature 1 along Y, 2 instances, pitch 0 mm."),
    ]
    return [
        dict(id=name, task=kind, prompt=PLATE + prompt, canonical=[PLATE + ref for ref in refs])
        for kind, items in (("explicit", explicit), ("ask", ask), ("reject", reject))
        for name, prompt, *refs in items
    ]
