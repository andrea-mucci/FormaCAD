"""Independent placement questions with paired explicit answers and impossible solids."""

STOCK = "Plate width 142 mm, depth 86 mm, thickness 9 mm"
# Both named references yield feasible distinct placements. The ambiguous prompts
# name the two alternatives. Either can be intended by the author.
PAIRS = [
    (
        "horizontal",
        "X inset 23 mm from the left or right edge, center Y 12 mm",
        "x",
        23,
        12,
        "left",
        "right",
        "X inset 23 mm from the {} edge, center Y 12 mm",
    ),
    (
        "vertical",
        "center X 19 mm, Y inset 14 mm from the top or bottom edge",
        "y",
        19,
        14,
        "top",
        "bottom",
        "center X 19 mm, Y inset 14 mm from the {} edge",
    ),
    (
        "origin-x",
        "X 31 mm from either the center or the left edge, center Y 8 mm",
        "x",
        31,
        8,
        "center",
        "left",
        "X 31 mm from the {}, center Y 8 mm",
    ),
    (
        "origin-y",
        "center X 17 mm, Y 21 mm from either the center or the bottom edge",
        "y",
        17,
        21,
        "center",
        "bottom",
        "center X 17 mm, Y 21 mm from the {}",
    ),
]


def target(axis, x, y, anchor):
    f = dict(
        kind="hole",
        mirror="none",
        x_from="center",
        y_from="center",
        x="f1_x",
        y="f1_y",
        diameter="f1_diameter",
    )
    f[axis + "_from"] = anchor
    return dict(
        parameters=dict(width=142, depth=86, thickness=9, f1_x=x, f1_y=y, f1_diameter=8),
        features=[f],
        edits=[dict(width=153), dict(depth=94), dict(f1_diameter=10)],
    )


def cases():
    for name, text, axis, x, y, a, b, answer in PAIRS:

        def prompt(location, join):
            return STOCK + join + "through hole, single, " + location + ", diameter 8 mm."

        choices = [target(axis, x, y, anchor) for anchor in (a, b)]
        yield dict(
            id=name,
            group="ask",
            prompt=prompt(text, ". Add a "),
            target=None,
            axis=axis,
            anchors=[a, b],
            choices=choices,
        )
        for i, (anchor, t) in enumerate(zip((a, b), choices, strict=True)):
            location = answer.format(
                anchor + (" edge" if name.startswith("origin") and anchor != "center" else "")
            )
            yield dict(
                id=name + "-" + anchor,
                group="explicit",
                prompt=prompt(location, (". Add a ", ", followed by a ")[i]),
                target=t,
            )
    for name, text in [
        ("outside", "Through hole, single, center X 82 mm, center Y 4 mm, diameter 6 mm."),
        ("breakout", "Through hole, single, left inset 3 mm, center Y 7 mm, diameter 12 mm."),
        (
            "deep",
            "Blind round pocket, single, center X 15 mm, center Y 3 mm, diameter 16 mm, recess depth 11 mm.",
        ),
        (
            "intersect",
            "Through hole, single, center X 8 mm, center Y 6 mm, diameter 14 mm. Through hole, single, center X 10 mm, center Y 8 mm, diameter 12 mm.",
        ),
    ]:
        yield dict(id=name, group="invalid", prompt=STOCK + ". " + text, target=None)
