"""AI-written paired measurement probes. All dimensions in the target layouts are mm."""

from .wording7 import reference

# Each row describes the same editable design three ways. The last replacement
# removes required information or makes one instruction contradictory.
CASES = [
    (
        (151, 79, 10),
        [("hole", -31, 7, 12.7), ("boss", 32, "f1_y", 16, 5)],
        "Hole X -31 mm Y 7 mm diameter 12.7 mm. Boss X 32 mm Y same as feature 1 diameter 16 mm height 5 mm.",
        "Hole X -3.1 cm Y 7 mm diameter 0.5 in. Boss X 32 mm Y same as feature 1 diameter 1.6 cm height 5 mm.",
        "Drill a hole 12.7 in diameter at (-31,7). Put a boss at X 32, tracking the hole Y, diameter 16 and height 5.",
        "diameter 0.5 in",
        "diameter 0.5 in or 10 mm",
    ),
    (
        (139, 84, 11),
        [("pocket", -33, -8, 18, 3), ("rectangle", 26, "-f1_y", 25.4, 14)],
        "Pocket X -33 mm Y -8 mm diameter 18 mm depth 3 mm. Window X 26 mm Y opposite of feature 1 length 25.4 mm width 14 mm.",
        "Pocket X -33 mm Y -0.8 cm diameter 18 mm depth 3 mm. Window X 2.6 cm Y opposite of feature 1 length 1 inch width 14 mm.",
        "Cut a pocket 18 in diameter and 3 deep at (-33,-8). Add a 25.4 by 14 window at X 26. Set its Y opposite to the pocket Y.",
        "depth 3 mm",
        "depth unknown",
    ),
    (
        (158, 82, 9),
        [("hole", -38, 4, 10), ("hole", "-f1_x", "f1_y", "f1_diameter")],
        "Hole X -38 mm Y 4 mm diameter 10 mm. Hole X opposite of feature 1 Y same as feature 1 diameter same as feature 1.",
        "Hole X -3.8 cm Y 0.4 cm diameter 10 mm. Hole X opposite of feature 1 Y same as feature 1 diameter same as feature 1.",
        "The first hole goes at (-38,4), 10 in diameter. Mirror its X for the second hole. Link the second Y and diameter to the first.",
        "diameter 10 mm",
        "radius or diameter 10 mm",
    ),
    (
        (147, 75, 12),
        [("boss", -32, -5, 20, 6.35), ("pocket", 31, 6, "f1_diameter", 4)],
        "Boss X -32 mm Y -5 mm diameter 20 mm height 6.35 mm. Pocket X 31 mm Y 6 mm diameter same as feature 1 depth 4 mm.",
        "Boss X -32 mm Y -5 mm diameter 2 cm height 0.25 inches. Pocket X 31 mm Y 6 mm diameter same as feature 1 depth 0.4 cm.",
        "Raise a boss at (-32,-5), 20 in diameter. Cut a pocket at (31,6) to depth 4. Match the pocket diameter to the boss. Make the boss 6.35 high.",
        "height 0.25 inches",
        "height 0.25 to 0.5 inches",
    ),
    (
        (153, 86, 10),
        [("rectangle", -29, 8, 24, 13), ("rectangle", 34, -9, "f1_length", 17)],
        "Window X -29 mm Y 8 mm length 24 mm width 13 mm. Window X 34 mm Y -9 mm length same as feature 1 width 17 mm.",
        "Window X -2.9 cm Y 8 mm length 2.4 cm width 13 mm. Window X 34 mm Y -9 mm length same as feature 1 width 1.7 cm.",
        "Put a window at (-29,8) and another window at (34,-9). Their widths are 13 and 17 respectively. Make the first length 24 and link the second length to it.",
        "width 1.7 cm",
        "width unspecified",
    ),
    (
        (162, 88, 12),
        [
            ("hole", -42, 9, 8),
            ("rectangle", 0, "f1_y", 22, 12),
            ("boss", 42, "-f2_y", "f1_diameter", 4),
        ],
        "Hole X -42 mm Y 9 mm diameter 8 mm. Window X 0 mm Y same as feature 1 length 22 mm width 12 mm. Boss X 42 mm Y opposite of feature 2 diameter same as feature 1 height 4 mm.",
        "Hole X -4.2 cm Y 9 mm diameter 8 mm. Window X 0 mm Y same as feature 1 length 2.2 cm width 12 mm. Boss X 42 mm Y opposite of feature 2 diameter same as feature 1 height 0.4 cm.",
        "Put a hole 8 in diameter at (-42,9). Add a window at X 0, length 22 and width 12. Add a boss at X 42, height 4. Link window Y to hole Y, boss Y to negative window Y and boss diameter to hole diameter.",
        "height 0.4 cm",
        "height 0.4 cm or 9 mm",
    ),
    (
        (157, 83, 11),
        [
            ("pocket", -39, -7, 16, 3),
            ("pocket", 0, 6, 15, 4),
            ("pocket", 39, "f1_y", "f2_diameter", "f1_recess"),
        ],
        "Pocket X -39 mm Y -7 mm diameter 16 mm depth 3 mm. Pocket X 0 mm Y 6 mm diameter 15 mm depth 4 mm. Pocket X 39 mm Y same as feature 1 diameter same as feature 2 depth same as feature 1.",
        "Pocket X -39 mm Y -7 mm diameter 1.6 cm depth 3 mm. Pocket X 0 mm Y 6 mm diameter 15 mm depth 0.4 cm. Pocket X 3.9 cm Y same as feature 1 diameter same as feature 2 depth same as feature 1.",
        "Pocket one goes at (-39,-7), 16 across and 3 deep. Pocket two goes at (0,6), 15 across and 4 deep. Pocket three has X 39. Follow the first for Y and depth and the second for diameter.",
        "depth same as feature 1",
        "depth same as either earlier feature",
    ),
    (
        (149, 77, 9),
        [("boss", -30, 5, 19, 5), ("hole", 25.4, -8, 6.35)],
        "Boss X -30 mm Y 5 mm diameter 19 mm height 5 mm. Hole X 25.4 mm Y -8 mm diameter 6.35 mm.",
        "Boss X -3 cm Y 5 mm diameter 19 mm height 5 mm. Hole X 1 in Y -8 mm diameter 0.25 in.",
        "Add a boss at (-30,5), 19 in diameter and 5 high. Drill a through hole 6.35 in diameter at (25.4,-8).",
        "X 1 in",
        "X unknown",
    ),
]


def inputs():
    for i, (size, layout, metric, mixed, prose, old, new) in enumerate(CASES, 1):
        target = reference(layout)
        target["parameters"].update(zip(("width", "depth", "thickness"), size, strict=True))
        prefix = "Plate " + " x ".join(map(str, size)) + " mm. "
        if mixed.count(old) != 1:
            raise ValueError("Invalid paired control")
        for style, text in [
            ("metric", metric),
            ("mixed", mixed),
            ("prose", prose),
            ("control", mixed.replace(old, new)),
        ]:
            yield dict(
                suite="measure_" + style,
                layout=i,
                text=prefix + text,
                request=None if style == "control" else target,
            )
