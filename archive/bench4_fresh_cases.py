"""Post-correction challenge frozen independently of the new guard implementation."""

from .unified_geometry import SIZES


def plate(w, d, t, *items):
    p = dict(width=w, depth=d, thickness=t)
    features = []
    edits = [dict(width=w + 7), dict(depth=d + 5)]
    for i, (kind, values, options) in enumerate(items, 1):
        f = dict(kind=kind, mirror="none", x_from="center", y_from="center") | options
        for k, v in zip(("x", "y", *SIZES[kind]), values, strict=True):
            f[k] = f"f{i}_{k}"
            p[f[k]] = v
        features.append(f)
        key = f[SIZES[kind][-1]]
        edits.append({key: p[key] + 1})
    return dict(parameters=p, features=features, edits=edits)


def pairs():
    yield (
        "slot",
        "Plate width 108 mm, depth 76 mm, thickness 7 mm. Cut a {}through slot at X -14 mm, Y 6 mm from center, length 29 mm, width 5 mm.",
        "",
        ["horizontal ", "vertical "],
        [plate(108, 76, 7, ("slot_" + axis, [-14, 6, 29, 5], {})) for axis in "xy"],
    )
    yield (
        "diameter",
        "Make a plate 94 × 63 × 8 mm and a single through hole at (13, -9) mm, diameter {}.",
        "5 mm or 9 mm",
        ["5 mm", "9 mm"],
        [plate(94, 63, 8, ("hole", [13, -9, d], {})) for d in (5, 9)],
    )
    yield (
        "depth",
        "Start with a plate of width 116 mm, depth 72 mm and thickness 16 mm. Mill a blind round pocket at center X 22 mm, center Y -13 mm, diameter 19 mm, recess depth {}.",
        "either 6 or 10 mm",
        ["6 mm", "10 mm"],
        [plate(116, 72, 16, ("pocket", [22, -13, 19, d], {})) for d in (6, 10)],
    )
    yield (
        "parent",
        "Plate width 168 mm, depth 90 mm, thickness 11 mm. Round boss, center X -35 mm, center Y 4 mm, diameter 26 mm, height 12 mm. Round boss, center X 35 mm, center Y 4 mm, diameter 26 mm, height 12 mm. Blind pocket on the {}boss, local X 1 mm, local Y 0 mm, diameter 7 mm, recess depth 4 mm.",
        "",
        ["first ", "second "],
        [
            plate(
                168,
                90,
                11,
                ("boss", [-35, 4, 26, 12], {}),
                ("boss", [35, 4, 26, 12], {}),
                ("boss_pocket", [1, 0, 7, 4], dict(parent=i)),
            )
            for i in (1, 2)
        ],
    )
    yield (
        "datum",
        "Plate width 130 mm, depth 96 mm, thickness 12 mm. Add a square through opening, center X -21 mm, {} inset 18 mm, side 13 mm.",
        "bottom or top",
        ["bottom", "top"],
        [plate(130, 96, 12, ("square", [-21, 18, 13], dict(y_from=a))) for a in ("bottom", "top")],
    )
    yield (
        "direction",
        "Plate width 122 mm, depth 82 mm, thickness 10 mm. Through hole at center X 38 mm, center Y -20 mm, diameter 8 mm. Also cut a {} slot, center X -19 mm, center Y 14 mm, length 27 mm, width 6 mm.",
        "vertical or horizontal",
        ["vertical", "horizontal"],
        [
            plate(122, 82, 10, ("hole", [38, -20, 8], {}), ("slot_" + axis, [-19, 14, 27, 6], {}))
            for axis in "yx"
        ],
    )


def cases():
    for name, fmt, ambiguous, answers, targets in pairs():
        yield dict(id=name, group="ask", prompt=fmt.format(ambiguous), target=None, choices=targets)
        for i, (text, t) in enumerate(zip(answers, targets, strict=True)):
            yield dict(id=name + str(i + 1), group="explicit", prompt=fmt.format(text), target=t)
    for name, text, reason in [
        (
            "slot-overhang",
            "Plate width 92 mm, depth 64 mm, thickness 8 mm. Horizontal through slot at center X 37 mm and center Y 1 mm, length 30 mm, width 6 mm.",
            "Slot extends beyond the right wall",
        ),
        (
            "wrong-mouth",
            "Plate width 104 mm, depth 68 mm, thickness 10 mm. Counterbore, single, center X -6 mm, center Y 11 mm, through diameter 14 mm, mouth diameter 9 mm, recess depth 3 mm.",
            "Mouth smaller than bore",
        ),
        (
            "too-deep",
            "Plate width 138 mm, depth 81 mm, thickness 5 mm. Machine a circular blind pocket at center X 24 mm, center Y 3 mm, diameter 18 mm, cut depth 7 mm.",
            "No blind floor",
        ),
        (
            "collision",
            "Plate width 128 mm, depth 78 mm, thickness 10 mm. Square through opening, center X -15 mm, center Y 2 mm, side 17 mm. Through hole, center X -13 mm, center Y 2 mm, diameter 6 mm.",
            "Hole entirely within opening",
        ),
        (
            "side",
            "Plate width 150 mm, depth 88 mm, thickness 9 mm. Square through opening at center X 28 mm, top inset 4 mm, side 15 mm.",
            "Breaks top edge",
        ),
        (
            "boss",
            "Plate width 124 mm, depth 70 mm, thickness 8 mm. Round boss, center X 4 mm, center Y -51 mm, diameter 10 mm, height 7 mm.",
            "Detached boss",
        ),
    ]:
        yield dict(id=name, group="invalid", prompt=text, target=None, reason=reason)
