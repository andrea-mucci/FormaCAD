"""AI-written language probes fixed before inspecting the Gen-9 implementation.

The three descriptions in each row use the same plate and editable layout.
Bare measurements are millimetres. Numbered features follow introduction order.
"""

LAYOUTS = [
    (
        (151, 76, 10),
        [("hole", -39, 7, 9), ("boss", 2, 7, 17, 6), ("rectangle", 39, "f1_y", 19, 11)],
        "Can I have a 9 mm through hole at (-39,7), a round boss at (2,7) that's 17 across and 6 high, and a 19 by 11 through window? Put the window at X 39 and keep its Y tied to the hole.",
        "Drill a hole at (-39,7). Add a boss at (2,7), diameter 17, height 6. Cut a 19 by 11 window at X 39. Set the hole diameter to 9. Link the window Y to feature 1.",
        "Hole X -39 mm Y 7 mm diameter 9 mm. Boss X 2 mm Y 7 mm diameter 17 mm height 6 mm. Window X 39 mm Y same as feature 1 length 19 mm width 11 mm.",
    ),
    (
        (139, 68, 9),
        [("boss", 32, 5, 13, 4), ("hole", -33, -7, 13), ("pocket", 0, 1, "f2_diameter", 3)],
        "I'd like a round pad 13 in diameter and 4 high at (32,5). Drill a 13 diameter through hole at (-33,-7). At (0,1) sink a circular pocket 3 deep. Keep its diameter linked to that hole.",
        "Add a boss at (32,5), diameter 13. Drill a 13 mm hole at (-33,-7). Cut a pocket at (0,1), depth 3. Make the boss 4 high. Link the pocket diameter to feature 2.",
        "Boss X 32 mm Y 5 mm diameter 13 mm height 4 mm. Hole X -33 mm Y -7 mm diameter 13 mm. Pocket X 0 mm Y 1 mm diameter same as feature 2 depth 3 mm.",
    ),
    (
        (155, 84, 12),
        [("pocket", -38, -8, 16, 4), ("rectangle", 0, -8, 18, 15), ("boss", 38, "-f2_y", 15, 7)],
        "Start with a round pocket 16 across and 4 deep at (-38,-8), then a through window measuring 18 by 15 at (0,-8). I need a 15 diameter boss standing 7 high at X 38. Its Y should always be the negative of the window's Y.",
        "Cut a pocket at (-38,-8), diameter 16. Cut an 18 by 15 through window at (0,-8). Raise a boss at X 38, diameter 15, height 7. Set the pocket depth to 4. Keep the boss Y opposite of feature 2.",
        "Pocket X -38 mm Y -8 mm diameter 16 mm depth 4 mm. Window X 0 mm Y -8 mm length 18 mm width 15 mm. Boss X 38 mm Y opposite of feature 2 diameter 15 mm height 7 mm.",
    ),
    (
        (143, 81, 11),
        [("pocket", 37, 6, 19, 4), ("pocket", -35, 1, 14, 4), ("pocket", 0, -7, 12, "f1_recess")],
        "Please make three circular pockets. The first goes at (37,6), diameter 19 and depth 4. The second goes at (-35,1), diameter 14 and depth 4. The last goes at (0,-7), diameter 12, and should track the first pocket's depth.",
        "Pocket at (37,6), diameter 19. Pocket at (-35,1), diameter 14. Pocket at (0,-7), diameter 12. Feature 2 depth is 4. Feature 1 depth is 4. Link feature 3 depth to feature 1.",
        "Pocket X 37 mm Y 6 mm diameter 19 mm depth 4 mm. Pocket X -35 mm Y 1 mm diameter 14 mm depth 4 mm. Pocket X 0 mm Y -7 mm diameter 12 mm depth same as feature 1.",
    ),
    (
        (119, 65, 8),
        [("hole", -28, 3, 8), ("hole", "-f1_x", "f1_y", "f1_diameter")],
        "Put an 8 mm through hole at (-28,3). I want a second hole that follows the first one. Negate the first X for its X and keep the same Y and diameter as the first.",
        "Drill a hole at (-28,3). Add another hole with X opposite of feature 1. The first hole needs diameter 8. Link the second hole Y to the first. Link the second hole diameter to the first.",
        "Hole X -28 mm Y 3 mm diameter 8 mm. Hole X opposite of feature 1 Y same as feature 1 diameter same as feature 1.",
    ),
    (
        (133, 73, 9),
        [("rectangle", -32, -6, 22, 12), ("rectangle", 31, 9, "f1_length", 14)],
        "I'd like a 22 by 12 rectangular opening right through at (-32,-6). Cut another through window at (31,9), 14 wide. Make its length follow the first one.",
        "Cut a rectangular window at (-32,-6), length 22. Cut another window at (31,9), length linked to feature 1. Set the first width to 12 and the second width to 14.",
        "Window X -32 mm Y -6 mm length 22 mm width 12 mm. Window X 31 mm Y 9 mm length same as feature 1 width 14 mm.",
    ),
    (
        (157, 83, 10),
        [
            ("boss", -42, 9, 18, 7),
            ("hole", 0, "f1_y", 8),
            ("pocket", "-f1_x", "f2_y", "f2_diameter", 3),
        ],
        "Raise an 18 mm round boss 7 high at (-42,9). Drill an 8 mm hole at X 0 with Y linked to the boss. Cut a circular recess 3 deep. Its X should negate the boss X, its Y should follow the hole Y and its diameter should track the hole diameter.",
        "Add a boss at (-42,9), diameter 18, height 7. Drill a hole at X 0, diameter 8. Cut a pocket 3 deep, X opposite of feature 1. Link the hole Y to the boss. Link the pocket Y to the hole. Link the pocket diameter to the hole.",
        "Boss X -42 mm Y 9 mm diameter 18 mm height 7 mm. Hole X 0 mm Y same as feature 1 diameter 8 mm. Pocket X opposite of feature 1 Y same as feature 2 diameter same as feature 2 depth 3 mm.",
    ),
    (
        (127, 71, 9),
        [("rectangle", 29, -5, 18, 10), ("boss", -28, 6, 14, 5)],
        "On the right at (29,-5) I need an 18 by 10 through window. Over at (-28,6) give me a cylindrical boss 14 across and 5 tall.",
        "Make a window at (29,-5). Add a boss at (-28,6). The window is 18 long and 10 wide. The boss is 14 in diameter and 5 high.",
        "Window X 29 mm Y -5 mm length 18 mm width 10 mm. Boss X -28 mm Y 6 mm diameter 14 mm height 5 mm.",
    ),
    (
        (149, 79, 11),
        [("hole", 37, 0, 10), ("pocket", -35, 0, 10, 4), ("rectangle", 1, -9, 15, 12)],
        "Please drill a 10 mm hole through at (37,0), sink a round pocket 10 across and 4 deep at (-35,0), and cut a 15 by 12 through opening at (1,-9).",
        "Drill a hole at (37,0). Cut a pocket at (-35,0). Cut a 15 by 12 through window at (1,-9). The pocket needs diameter 10 and depth 4. The hole needs diameter 10.",
        "Hole X 37 mm Y 0 mm diameter 10 mm. Pocket X -35 mm Y 0 mm diameter 10 mm depth 4 mm. Window X 1 mm Y -9 mm length 15 mm width 12 mm.",
    ),
    (
        (137, 75, 10),
        [("boss", 31, -8, 16, 5), ("boss", "-f1_x", 7, 12, "f1_height")],
        "Put a round boss at (31,-8), 16 across and 5 tall. Make another boss 12 across at Y 7. Its X should stay opposite the first X and its height should follow the first height.",
        "Add a boss at (31,-8), diameter 16. Add a boss at Y 7, diameter 12. Set the first height to 5. The second X is opposite of feature 1. The second height is linked to feature 1.",
        "Boss X 31 mm Y -8 mm diameter 16 mm height 5 mm. Boss X opposite of feature 1 Y 7 mm diameter 12 mm height same as feature 1.",
    ),
]

# Replace the final source in the deferred variant. Each switch preserves the
# nominal shape, but changing either independent driver distinguishes the links.
SWAPS = [
    (1, "window Y to feature 1", "window Y to feature 2", "f3_y", "f2_y"),
    (
        2,
        "pocket diameter to feature 2",
        "pocket diameter to feature 1",
        "f3_diameter",
        "f1_diameter",
    ),
    (3, "boss Y opposite of feature 2", "boss Y opposite of feature 1", "f3_y", "f1_y"),
    (4, "feature 3 depth to feature 1", "feature 3 depth to feature 2", "f3_recess", "f2_recess"),
]

CONTROLS = [
    (1, "deferred", "reference", "to feature 1", "to feature 4"),
    (1, "labelled", "missing", "width 11 mm", "width unknown"),
    (
        2,
        "deferred",
        "reference",
        "pocket diameter to feature 2",
        "pocket diameter to the pocket itself",
    ),
    (2, "prose", "geometry", "(32,5)", "(69,5)"),
    (3, "deferred", "unsupported", "opposite of feature 2", "twice the Y of feature 2"),
    (3, "labelled", "geometry", "depth 4 mm", "depth 13 mm"),
    (4, "deferred", "conflict", "depth to feature 1", "depth to feature 1 or feature 2"),
    (4, "labelled", "negation", "Pocket X 0", "Do not cut the pocket X 0"),
    (5, "deferred", "missing", "diameter 8", "diameter undecided"),
    (5, "prose", "negation", "I want a second hole", "I do not want a second hole"),
    (6, "deferred", "geometry", "(31,9)", "(-32,-6)"),
    (6, "labelled", "reference", "length same as feature 1", "length same as feature 2"),
    (7, "deferred", "missing", "pocket Y to the hole", "pocket Y later"),
    (7, "prose", "unsupported", "negate the boss X", "be half the boss X"),
    (8, "deferred", "negation", "Add a boss", "Skip the boss"),
    (8, "labelled", "conflict", "height 5 mm", "height 5 mm or 8 mm"),
    (9, "deferred", "geometry", "(1,-9)", "(37,0)"),
    (9, "prose", "missing", "4 deep", "unspecified depth"),
    (10, "deferred", "reference", "height is linked to feature 1", "height is linked to feature 3"),
    (10, "labelled", "negation", "Boss X opposite", "Omit the boss X opposite"),
]
