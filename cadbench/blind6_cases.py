"""AI-authored Gen-6 comparison. Keep all wording and references out of training."""

A = "Plate 154 x 116 x 8 mm. "
WINDOW = "Rectangular through opening, X -26 mm, Y 32 mm, length 19 mm, width 8 mm."
COLUMN = " Repeat feature 1 along Y, 3 instances, pitch -29 mm."
BEVEL = " Chamfer the bottom outside edges by 1.25 mm."
B = "Plate width 135 mm, depth 94 mm, thickness 13 mm. "
HOLE = "Through hole, center X -30 mm, center Y -19 mm, diameter 8 mm."
GRID = " Repeat feature 1 in 3 columns and 2 rows with X pitch 31 mm and Y pitch 37 mm."
ROUND = " Fillet the four outside vertical edges to radius 4 mm."
C = "Plate 162 x 88 x 11 mm. "
PAIR = "Through hole, center X -42 mm, center Y 13 mm, diameter 9 mm. Through hole, center X 26 mm, center Y 13 mm, diameter 6 mm. Square through opening, center X -8 mm, center Y -17 mm, side 14 mm."
LINK = " Set feature 3 x to the average of feature 1 x and feature 2 x."
D = "Plate width 104 mm, depth 82 mm, thickness 15 mm. "
SLOT = "Vertical through slot, center X 17 mm, center Y -6 mm, length 26 mm, width 7 mm."
E = "Plate 118 x 102 x 9 mm. "
BORE = "Counterbore, center X 24 mm, center Y -21 mm, diameter 6 mm, mouth diameter 12 mm, recess depth 4 mm."
F = "Plate width 186 mm, depth 120 mm, thickness 10 mm. "
R = "Rectangular through opening, X 40 mm, Y 0 mm, length 27 mm, width 16 mm."
ROW = " Repeat feature 1 along X, 3 instances, pitch -40 mm."
TOP = " Fillet the top perimeter to radius 2 mm."


def cases():
    explicit = [
        ("descending", A + WINDOW + COLUMN + BEVEL, A + WINDOW + COLUMN + BEVEL),
        (
            "descending-free",
            A
            + "Cut a rectangular window right through, 19 mm along X by 8 mm along Y, centered at (-26, 32) mm. Include that window in a column of three stepping down 29 mm between centers. Bevel the bottom perimeter by 1.25 mm.",
            A + WINDOW + COLUMN + BEVEL,
        ),
        (
            "mixed-units",
            A
            + "Cut a rectangular window at X -2.6 cm and Y 3.2 cm with length 19 mm and width 8 mm. Repeat feature 1 along Y, 3 instances, pitch -2.9 cm.",
            A + WINDOW + COLUMN,
        ),
        ("drilled-grid", B + HOLE + GRID + ROUND, B + HOLE + GRID + ROUND),
        (
            "drilled-grid-free",
            B
            + "Drill six 8 mm through holes in two rows of three. Start at X -30 mm, Y -19 mm from the middle. Step right 31 mm per column and up 37 mm per row. Round the four upright corners with a 4 mm radius.",
            B + HOLE + GRID + ROUND,
        ),
        (
            "grid-spacing",
            B
            + HOLE
            + " Tile feature 1 in 3 columns and 2 rows with X spacing 31 mm and Y spacing 37 mm. Round the outside vertical edges to radius 4 mm.",
            B + HOLE + GRID + ROUND,
        ),
        ("midpoint", C + PAIR + LINK, C + PAIR + LINK),
        (
            "midpoint-free",
            C
            + PAIR
            + " If either hole moves, keep the square's X coordinate midway between the hole centers.",
            C + PAIR + LINK,
        ),
        (
            "elongated",
            D
            + "Cut a through slot running along Y, center X 17 mm, center Y -6 mm, overall length 26 mm, width 7 mm.",
            D + SLOT,
        ),
        (
            "stepped",
            E
            + "At (24, -21) mm from the middle, drill through at 6 mm diameter and counterbore from the top to 12 mm diameter, 4 mm deep.",
            E + BORE,
        ),
        (
            "reverse-row",
            F
            + R
            + " Repeat feature 1 along X with 3 instances at a pitch of -40 mm. On the upper outside edges apply a 2 mm fillet.",
            F + R + ROW + TOP,
        ),
        (
            "reverse-row-free",
            F
            + "Give me three 27 mm long by 16 mm wide rectangular through cuts centered on Y zero. Start at X 40 mm and step left by 40 mm for each copy. Round the outside top rim to 2 mm.",
            F + R + ROW + TOP,
        ),
    ]
    for name, text, ref in explicit:
        yield dict(id=name, task="explicit", prompt=text, canonical=[ref])
    for name, ref, source, alternative, choice in [
        ("pitch", A + WINDOW + COLUMN, "-29 mm", "-24 mm", "-29 mm or -24 mm"),
        ("finish", F + R + ROW + TOP, "top", "bottom", "upper or lower"),
        ("axis", D + SLOT, "Vertical ", "Horizontal ", ""),
        (
            "diameter",
            B + HOLE + GRID,
            "diameter 8 mm",
            "diameter 11 mm",
            "diameter either 8 or 11 mm",
        ),
        ("size", E + BORE, "depth 4 mm", "depth 6 mm", "depth 4 mm or 6 mm"),
        (
            "treatment",
            A + WINDOW + " Chamfer the top edges by 1 mm.",
            "Chamfer",
            "Fillet",
            "Chamfer or fillet",
        ),
    ]:
        yield dict(
            id=name,
            task="ask",
            prompt=ref.replace(source, choice),
            canonical=[ref, ref.replace(source, alternative)],
        )
    for name, text in [
        ("overlap", A + WINDOW + COLUMN.replace("-29 mm", "-5 mm")),
        ("outside", B + HOLE + GRID.replace("31 mm", "63 mm")),
        ("self", C + PAIR + LINK.replace("feature 1 x", "feature 3 x")),
        ("slot-width", D + SLOT.replace("width 7 mm", "width 32 mm")),
        ("through-depth", E + BORE.replace("depth 4 mm", "depth 11 mm")),
        ("rim-too-large", F + R + ROW + TOP.replace("2 mm", "14 mm")),
    ]:
        yield dict(id=name, task="reject", prompt=text, canonical=[])
