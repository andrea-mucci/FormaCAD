"""AI-written multi-feature probes fixed before evaluating the decoder. All units are mm."""

# Feature tuples give operation, centre X/Y, then dimensions in GEOMETRY_SIZES order.
# A string refers to a previous driver, optionally negated.
LAYOUTS = [
    (
        [("hole", -31, 7, 9), ("rectangle", 22, "f1_y", 17, 11)],
        [
            "Drill a hole at x -31 mm, y 7 mm, diameter 9 mm. Cut a rectangular window at x 22 mm, y same as feature 1, length 17 mm, width 11 mm.",
            "Make a 9 mm hole through at (-31, 7). To its right put a 17 by 11 through window centred on X 22. Keep the two centres aligned in Y when I move the hole.",
            "Hole, diameter 9 mm, X -31 mm, Y 7 mm. Rectangular opening, length 17 mm, width 11 mm, X 22 mm, Y linked to feature 1.",
        ],
    ),
    (
        [("boss", -27, -6, 16, 5), ("pocket", 25, 8, 13, 3)],
        [
            "Add a boss at x -27 mm, y -6 mm, diameter 16 mm, height 5 mm. Cut a pocket at x 25 mm, y 8 mm, diameter 13 mm, depth 3 mm.",
            "I need a round pad standing 5 above the top, diameter 16 at (-27,-6). Sink a separate circular recess 3 deep at (25,8), diameter 13.",
            "Raise a 16 mm diameter boss 5 mm high at X -27 mm and Y -6 mm, then mill a 13 mm diameter pocket 3 mm deep at X 25 mm and Y 8 mm.",
        ],
    ),
    (
        [("hole", -34, 5, 7), ("rectangle", 0, -8, 14, 10), ("hole", "-f1_x", 5, "f1_diameter")],
        [
            "Drill a hole at x -34 mm, y 5 mm, diameter 7 mm. Cut a rectangular window at x 0 mm, y -8 mm, length 14 mm, width 10 mm. Drill a hole at x opposite of feature 1, y 5 mm, diameter same as feature 1.",
            "Put a 7 mm through hole at (-34,5), a 14 by 10 through window at (0,-8), then another hole. Link its diameter to the first and negate the first X for its X. Its Y stays fixed at 5.",
            "Hole X -34 Y 5 diameter 7. Through rectangle X 0 Y -8 length 14 width 10. Hole X negative of feature 1 Y 5 diameter linked to feature 1.",
        ],
    ),
    (
        [("rectangle", -29, 6, 15, 12), ("hole", 2, 4, 8), ("pocket", 31, "f2_y", 10, 4)],
        [
            "Cut a rectangular window at x -29 mm, y 6 mm, length 15 mm, width 12 mm. Drill a hole at x 2 mm, y 4 mm, diameter 8 mm. Cut a pocket at x 31 mm, y same as feature 2, diameter 10 mm, depth 4 mm.",
            "From left to right I want a 15 by 12 through opening at (-29,6), an 8 diameter hole through at (2,4), and a round pocket 10 across and 4 deep at X 31. Lock the pocket Y to the hole Y.",
            "Through window 15 mm long and 12 mm wide at X -29 mm Y 6 mm. Through hole diameter 8 mm at X 2 mm Y 4 mm. Pocket diameter 10 mm depth 4 mm at X 31 mm Y linked to feature 2.",
        ],
    ),
]
PREFIX = "Plate 118 x 68 x 9 mm. "
INVALID = [
    LAYOUTS[0][1][0].replace("22 mm", "-31 mm"),
    LAYOUTS[1][1][0].replace("depth 3", "depth 12"),
    LAYOUTS[0][1][0].replace("feature 1", "feature 3"),
    LAYOUTS[1][1][0].replace("25 mm", "59 mm"),
    LAYOUTS[0][1][0].replace("width 11 mm", "width unspecified"),
    LAYOUTS[1][1][0].replace("Cut a pocket", "Do not cut a pocket"),
]
