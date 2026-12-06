"""Fixed AI-authored composition checks. Canonical references use the released Gen-4 syntax."""

BASE = "Plate 176 x 126 x 9 mm. "
RECT = "Rectangular through opening, X -34 mm, Y -17 mm, length 18 mm, width 11 mm. "
GRID = "Repeat feature 1 in 3 columns and 2 rows with X pitch 34 mm and Y pitch 35 mm. "
RIM = "Chamfer the outside bottom edges by 1.5 mm."
HOLE = "Through hole, single, center X 32 mm, center Y 0 mm, diameter 7 mm. "
LINE = "Repeat feature 1 along X, 3 instances, pitch -32 mm. "
ROUND = "Fillet the four outside vertical edges to radius 3 mm."


def cases():
    window = "Cut a rectangular window at X -34 mm and Y -17 mm with length 18 mm and width 11 mm. "
    grid = "Arrange feature 1 in 3 columns and 2 rows, X pitch 34 mm, Y pitch 35 mm. "
    bevel = "Give the underside perimeter a 1.5 mm bevel."
    line = "Repeat feature 1 along X with 3 instances at a pitch of -32 mm. "
    rounded = "Round the four upright edges with a 3 mm radius."
    for name, reference, variants, edit in [
        (
            "windows",
            RECT + GRID + RIM,
            [window + GRID + RIM, RECT + grid + RIM, RECT + GRID + bevel, window + grid + bevel],
            dict(pitch_y=40, f1_width=13, finish_size=2),
        ),
        (
            "row",
            HOLE + LINE + ROUND,
            [HOLE + line + ROUND, HOLE + LINE + rounded, HOLE + line + rounded],
            dict(pitch_x=-28, finish_size=4),
        ),
    ]:
        for i, text in enumerate([reference, *variants]):
            yield dict(
                id=name + str(i),
                group="canonical" if not i else "paraphrase",
                prompt=BASE + text,
                reference=BASE + reference,
                edit=edit,
            )
    for name, text in [
        ("overlap", RECT + GRID.replace("34 mm", "6 mm") + RIM),
        ("zero", HOLE + LINE.replace("-32 mm", "0 mm") + ROUND),
        ("missing", RECT.replace(", width 11 mm", "") + GRID + RIM),
        ("negated", HOLE + LINE + "Do not chamfer the bottom edges by 1.5 mm."),
        ("conflict", RECT + GRID + RIM + " Leave every edge sharp."),
        ("count", HOLE + LINE.replace("3 instances", "1 instances") + ROUND),
    ]:
        yield dict(id=name, group="reject", prompt=BASE + text)
    for name, text, answers in [
        (
            "size",
            RECT + GRID + RIM.replace("1.5 mm", "1.5 mm or 2 mm"),
            [RECT + GRID + RIM, RECT + GRID + RIM.replace("1.5 mm", "2 mm")],
        ),
        (
            "pitch",
            HOLE + LINE.replace("-32 mm", "-32 mm or -26 mm") + ROUND,
            [HOLE + LINE + ROUND, HOLE + LINE.replace("-32 mm", "-26 mm") + ROUND],
        ),
        (
            "edge",
            RECT + GRID + RIM.replace("bottom", "top or bottom"),
            [RECT + GRID + RIM.replace("bottom", "top"), RECT + GRID + RIM],
        ),
    ]:
        yield dict(id=name, group="ask", prompt=BASE + text, answers=[BASE + t for t in answers])
