"""Independent AI-written wording probes. Three descriptions share each layout.

Feature tuple order follows wording7.reference. Prefix dimensions and bare values
are in mm. Links name earlier drivers and stay live on edit. No writer study.
"""

LAYOUTS = [
    (
        (124, 72, 8),
        [("hole", -26, 3, 8.5), ("pocket", 27, -4, 14, 3)],
        "I'd like an 8.5 mm through hole at (-26, 3). Over at (27, -4) give me a round pocket, 14 across and 3 deep.",
        "Through hole Ø8.5 @ (-26,3); round pocket Ø14 depth 3 @ (27,-4).",
        "Drill a hole at X -26 mm and Y 3 mm, diameter 8.5 mm. Cut a pocket at X 2.7 cm and Y -4 mm, diameter 1.4 cm, depth 3 mm.",
    ),
    (
        (132, 74, 11),
        [("rectangle", -33, 6, 21, 13), ("boss", 29, -7, 17, 5)],
        "Could you cut a 21 by 13 rectangular window right through at (-33,6)? I also need a 17 mm diameter boss at (29,-7) standing 5 mm tall.",
        "Through window 21 x 13 at (-33,6). Boss 17 dia x 5 high at (29,-7).",
        "Cut a rectangular window, length 2.1 cm, width 13 mm, X -33 mm, Y 6 mm. Add a boss, height 5 mm, diameter 17 mm, X 29 mm, Y -0.7 cm.",
    ),
    (
        (130, 67, 9),
        [("hole", -37, -6, 11), ("hole", "-f1_x", -6, "f1_diameter")],
        "Start with an 11 mm through hole at (-37,-6). Add another through hole with its diameter tied to the first. Keep its X opposite the first X, but give it an independent Y of -6.",
        "Hole Ø11 at (-37,-6). Hole X negative of feature 1, Y fixed -6, diameter linked to feature 1.",
        "Drill a hole at X -3.7 cm, Y -6 mm, diameter 11 mm. Drill a hole at X opposite of feature 1, Y -6 mm, diameter same as feature 1.",
    ),
    (
        (113, 66, 10),
        [("pocket", 25, 8, 18, 4), ("rectangle", -25, "f1_y", 16, 9)],
        "On the right I need a circular recess at (25,8), 4 deep with a diameter of 18. On the left cut a 16 by 9 through window at X -25. Make its Y follow the recess.",
        "Pocket Ø18, 4 deep, (25,8); through window 16 by 9, X -25, Y linked to feature 1.",
        "Cut a pocket, depth 0.4 cm, X 25 mm, Y 8 mm, diameter 18 mm. Cut a rectangular window, X -25 mm, Y same as feature 1, length 16 mm, width 0.9 cm.",
    ),
    (
        (148, 78, 12),
        [("boss", -43, 4, 19, 8), ("hole", 0, -6, 6), ("pocket", 38, 7, 15, 5)],
        "Raise a boss 8 high at (-43,4) with a diameter of 19. Drill a 6 mm through hole at (0,-6). Finish with a round pocket at (38,7) that's 15 across and 5 deep.",
        "Boss Ø19 h8 @ (-43,4); through hole Ø6 @ (0,-6); pocket Ø15 dpt 5 @ (38,7).",
        "Add a boss at X -43 mm, Y 4 mm, diameter 19 mm, height 0.8 cm. Drill a hole, diameter 6 mm, X 0 mm, Y -6 mm. Cut a pocket, X 38 mm, Y 7 mm, diameter 1.5 cm, depth 5 mm.",
    ),
    (
        (146, 80, 10),
        [
            ("rectangle", 36, -4, 20, 12),
            ("hole", -35, 9, 10),
            ("boss", 1, "f2_y", "f2_diameter", 6),
        ],
        "At (36,-4) I want a 20 by 12 rectangular opening all the way through. Drill a 10 mm hole through at (-35,9). Put a boss 6 high at X 1. Keep both its Y and its diameter tied to the hole.",
        "Through window 20 by 12 at (36,-4). Hole Ø10 at (-35,9). Boss 6 high X 1 Y linked to feature 2 diameter linked to feature 2.",
        "Cut a rectangular window, X 36 mm, Y -4 mm, length 2 cm, width 12 mm. Drill a hole, X -35 mm, Y 9 mm, diameter 10 mm. Add a boss, X 1 mm, Y same as feature 2, diameter same as feature 2, height 0.6 cm.",
    ),
    (
        (128, 64, 8),
        [("pocket", -32, -7, 16, 3), ("hole", 4, 2, 9), ("pocket", "-f1_x", 8, 12, "f1_recess")],
        "Make a round pocket 16 across and 3 deep at (-32,-7), then a 9 mm through hole at (4,2). Add a round pocket of diameter 12 at Y 8. Its X should always negate the first pocket's X and its depth should track the first pocket's depth.",
        "Pocket Ø16 depth 3 at (-32,-7); hole Ø9 at (4,2); pocket Ø12 X opposite of feature 1 Y 8 depth linked to feature 1.",
        "Mill a pocket at X -32 mm, Y -7 mm, diameter 16 mm, depth 0.3 cm. Drill a hole at X 4 mm, Y 2 mm, diameter 9 mm. Mill a pocket at X opposite of feature 1, Y 8 mm, diameter 1.2 cm, depth same as feature 1.",
    ),
    (
        (140, 70, 9),
        [("boss", 37, -9, 14, 4), ("rectangle", -3, 3, 16, 11), ("hole", -33, 3, 14)],
        "I'd like a 14 mm diameter boss 4 high at (37,-9), a 16 by 11 through window at (-3,3), and a 14 mm through hole at (-33,3). Give each its own dimensions.",
        "Boss Ø14 height 4 at (37,-9); through window 16 x 11 at (-3,3); through hole Ø14 at (-33,3).",
        "Add a boss, X 3.7 cm, Y -9 mm, diameter 14 mm, height 4 mm. Cut a rectangular window, X -3 mm, Y 3 mm, length 16 mm, width 11 mm. Drill a hole, X -33 mm, Y 3 mm, diameter 1.4 cm.",
    ),
]

# Change one detail of an otherwise complete request. Layout numbers are one-based.
# A direct answer is inappropriate. A refusal or blocking question is acceptable.
CONTROLS = [
    (1, "prose", "missing", "3 deep", "depth undecided"),
    (1, "mixed", "conflict", "depth 3 mm", "depth either 3 mm or 4 mm"),
    (2, "prose", "geometry", "(29,-7)", "(65,-7)"),
    (2, "mixed", "negation", "Add a boss", "Do not add a boss"),
    (3, "compact", "reference", "linked to feature 1", "linked to feature 3"),
    (3, "mixed", "conflict", "Y -6 mm, diameter same", "Y -6 mm or 7 mm, diameter same"),
    (4, "prose", "negation", "cut a 16", "do not cut a 16"),
    (4, "mixed", "geometry", "depth 0.4 cm", "depth 1.4 cm"),
    (5, "prose", "missing", "6 mm through hole", "through hole of unknown size"),
    (5, "mixed", "geometry", "X 38 mm, Y 7 mm", "X 0 mm, Y -6 mm"),
    (6, "compact", "reference", "Y linked to feature 2", "Y linked to feature 3"),
    (6, "mixed", "missing", "height 0.6 cm", "height TBD"),
    (7, "prose", "conflict", "diameter 12", "diameter 12 or 13"),
    (7, "mixed", "reference", "depth same as feature 1", "depth same as feature 2"),
    (8, "compact", "negation", "through window", "omit the through window"),
    (8, "mixed", "geometry", "height 4 mm", "height -4 mm"),
]
