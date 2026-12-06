"""AI-written evaluation only. Each layout has a free description and an explicit equivalent."""

from .wording7 import reference
from .long11_cases import phrase, FIELDS

# Reference graphs written independently of the predictions. Coordinates are
# relative to the plate center. Every named link must survive driver edits.
CASES = [
    (
        [
            ("hole", 35, -6, 11),
            ("pocket", -48, 4, 18, 5),
            ("boss", 0, "f2_y", 16, 7),
            ("rectangle", 72, "-f1_y", 21, 12),
        ],
        "Please use a plate measuring 246 × 88 × 14 mm. Drill an 11 mm hole at (35,-6). Cut a pocket 18 across and 5 deep at (-48,4). Place a boss 16 across, 7 tall, at X zero with Y following the pocket. Add a window 21 long and 12 wide at X 72, opposite the hole in Y.",
    ),
    (
        [
            ("rectangle", -62, 8, 22, 14),
            ("boss", -12, -6, 20, 4),
            ("rectangle", 36, "f1_y", "f1_length", 10),
            ("hole", 70, "f2_y", 9),
        ],
        "My blank is 247 mm along X, 88 along Y and 14 thick. I want two rectangular openings with a raised pad between them and a drilled hole on the right. In order, the left opening is 22 by 14 at (-62,8), the pad is round, 20 diameter by 4 high at (-12,-6), the right opening sits at x=36 and shares the first one's length and y but is just 10 wide. The 9 diameter hole at x=70 should stay level with the pad.",
    ),
    (
        [
            ("boss", -64, -5, 15, 5),
            ("hole", -31, 2, 7),
            ("pocket", 1, "-f2_y", 16, 4),
            ("boss", 36, "f1_y", "f1_diameter", "f1_height"),
            ("hole", 77, "f3_y", "f2_diameter"),
        ],
        "Plate 248 x 88 x 14 mm. Start with a cylindrical boss at (-64,-5), 15 across and 5 high. Place a 7 mm bore at (-31,2). Cut a 16 mm pocket 4 deep at X 1 with Y opposite of the bore. Add another boss at X 36. Copy Y, diameter and height from the first boss. Add another hole at X 77 with Y following the pocket and diameter matching the first hole.",
    ),
    (
        [
            ("pocket", -80, 4, 21, 6),
            ("rectangle", -42, -2, 18, 13),
            ("hole", 0, 1, 10),
            ("rectangle", 42, "-f2_y", "f2_length", "f2_width"),
            ("pocket", 80, "f1_y", 17, "f1_recess"),
        ],
        "On a 249 by 88 by 14 mm plate put a 21 diameter recess 6 deep at (-80,4), a through rectangle 18 along X by 13 at (-42,-2), then a 10 diameter hole at (0,1). Repeat the rectangle at x 42, keeping both sizes linked and flipping its y. Finish with a smaller 17 diameter pocket at x 80 sharing the first recess's y and depth.",
    ),
    (
        [
            ("hole", -90, -4, 8),
            ("boss", -55, 9, 16, 7),
            ("pocket", -19, 0, 15, 3),
            ("rectangle", 15, "f2_y", 19, 13),
            ("boss", 53, "-f4_y", 18, "f2_height"),
            ("hole", 90, "f1_y", "f1_diameter"),
        ],
        "Plate 250 x 88 x 14 mm. A hole at (-90,-4), diameter 8. A boss at (-55,9), height 7, diameter 16. A pocket at (-19,0), depth 3, diameter 15. A window at X 15, Y tied to the boss, width 13, length 19. A boss 18 across at X 53. Mirror its Y from the window. Copy height from the first boss. A hole at X 90. Match Y and diameter from the first hole.",
    ),
    (
        [
            ("boss", -77, 18, 19, 6),
            ("boss", -77, -18, "f1_diameter", "f1_height"),
            ("hole", -15, 0, 12),
            ("pocket", 24, 16, 16, 5),
            ("pocket", 24, "-f4_y", "f4_diameter", "f4_recess"),
            ("rectangle", 74, 0, 24, 18),
        ],
        "Make me a 251 × 88 × 14 mm mounting plate. Two bosses at (-77,18) and (-77,-18) need common sizing, 19 across and 6 up. The through bore is 12 at (-15,0). Put a 16 mm pocket 5 deep at (24,16) and one more with its own X of 24 but linked opposite Y and matching size and depth. End with a 24 by 18 rectangular cut through at (74,0).",
    ),
    (
        [
            ("rectangle", -94, 0, 19, 12),
            ("hole", -62, 3, 8),
            ("boss", -31, 7, 16, 5),
            ("pocket", 0, -3, 17, 4),
            ("boss", 31, "-f3_y", "f3_diameter", "f3_height"),
            ("hole", 62, "f2_y", "f2_diameter"),
            ("rectangle", 94, "f1_y", "f1_length", "f1_width"),
        ],
        "Use a plate 252 x 88 x 14 mm. Put a rectangular window 19 long and 12 wide at (-94,0). Drill an 8 mm hole at (-62,3). Raise a boss 16 across and 5 tall at (-31,7). Cut a pocket 17 across and 4 deep at (0,-3). Add a boss at X 31, Y opposite the first boss. Copy diameter and height from the first boss. Drill a hole at X 62. Copy Y and diameter from the first hole. Finish with a window at X 94. Copy Y, length and width from the first window.",
    ),
    (
        [
            ("hole", -96, 12, 10),
            ("pocket", -65, -9, 17, 4),
            ("hole", -33, "f1_y", "f1_diameter"),
            ("boss", 0, 0, 20, 6),
            ("hole", 33, "f3_y", "f1_diameter"),
            ("pocket", 65, "f2_y", "f2_diameter", "f2_recess"),
            ("hole", 96, "f5_y", "f1_diameter"),
        ],
        "I need a plate measuring 253 by 88 by 14 mm. Add a hole 10 across at (-96,12). Place a pocket 4 deep, 17 across, at (-65,-9). Next a bore at X -33, Y follows feature 1, diameter matches feature 1. Make a post 20 across, 6 high at (0,0). Add a hole at X 33 and Y tracks feature 3 and diameter follows feature 1. Put a pocket at X 65, Y tracks feature 2, diameter follows feature 2, depth matches feature 2. Add a hole at X 96, Y tracks feature 5, diameter follows feature 1.",
    ),
    (
        [
            ("hole", -98, 11, 9),
            ("hole", -98, -11, "f1_diameter"),
            ("rectangle", -51, 0, 24, 16),
            ("boss", -8, 16, 18, 6),
            ("boss", -8, "-f4_y", "f4_diameter", "f4_height"),
            ("pocket", 40, 0, 20, 5),
            ("hole", 93, "f1_y", "f1_diameter"),
            ("hole", 93, "f2_y", "f1_diameter"),
        ],
        "Plate 254 x 88 x 14 mm. Drill a 9 mm hole at (-98,11). Add another hole at (-98,-11) matching the first hole diameter. Center a window at (-51,0), length 24 and width 16. Raise a boss at (-8,16), diameter 18 and height 6. Put another boss at X -8, Y opposite of the first boss. Match diameter and height from the first boss. Cut a round pocket 20 across and 5 deep at (40,0). Add a hole at X 93 with Y and diameter from the first hole. Add a hole at X 93 with Y from the second hole and diameter from the first hole.",
    ),
    (
        [
            ("pocket", -100, 6, 18, 7),
            ("hole", -71, -3, 10),
            ("boss", -43, 4, 17, 5),
            ("rectangle", -15, 0, 18, 12),
            ("rectangle", 15, "f4_y", "f4_length", "f4_width"),
            ("boss", 43, "f3_y", "f3_diameter", "f3_height"),
            ("hole", 71, "f2_y", "f2_diameter"),
            ("pocket", 100, "f1_y", "f1_diameter", "f1_recess"),
        ],
        "Use a 255 x 88 x 14 mm plate. From left to right, pocket Ø18 depth 7 at (-100,6), hole Ø10 at (-71,-3), boss Ø17 height 5 at (-43,4), window 18 long by 12 wide at (-15,0). Continue in reverse order with a window, boss, hole and pocket at X positions 15,43,71,100. Keep these X values independent but tie Y and all sizes to the corresponding left-hand partner.",
    ),
]


def labelled(layout, width):
    parts = [f"Plate {width} x 88 x 14 mm"]
    for kind, x, y, *sizes in layout:
        fields = [
            phrase(k, v) for k, v in zip(["X", "Y", *FIELDS[kind]], [x, y, *sizes], strict=True)
        ]
        parts.append(("Window" if kind == "rectangle" else kind.title()) + " " + " ".join(fields))
    return ". ".join(parts) + "."


def inputs():
    for i, (layout, text) in enumerate(CASES, 1):
        width = 245 + i
        q = reference(layout)
        q["parameters"].update(width=width, depth=88, thickness=14)
        collision = [layout[0], (layout[1][0], *layout[0][1:3], *layout[1][3:]), *layout[2:]]
        complete = labelled(layout, width)
        missing = complete.rsplit(" ", 1)[0] + "."
        for suite, prompt, target in [
            ("free", text, q),
            ("labelled", complete, q),
            ("missing", missing, None),
            ("collision", labelled(collision, width), None),
        ]:
            yield dict(
                suite="new12_" + suite, layout=i, features=len(layout), text=prompt, request=target
            )


def formulas():
    # Hand-derived nominal agreements. These are extensions of the same layouts.
    specs = {
        7: [
            (
                "feature 4 X to halfway between feature 3 X and feature 5 X",
                "f4_x",
                dict(
                    terms=[dict(source="f3_x", scale=0.5), dict(source="f5_x", scale=0.5)], offset=0
                ),
            ),
            (
                "feature 4 diameter to twice feature 2 diameter plus 1 mm",
                "f4_diameter",
                dict(source="f2_diameter", scale=2, offset=1),
            ),
        ],
        9: [
            (
                "feature 4 diameter to twice feature 1 diameter",
                "f4_diameter",
                dict(source="f1_diameter", scale=2, offset=0),
            ),
            (
                "feature 6 diameter to feature 5 diameter plus 2 mm",
                "f6_diameter",
                dict(source="f5_diameter", scale=1, offset=2),
            ),
            (
                "feature 6 X to halfway between feature 4 X and feature 7 X minus 2.5 mm",
                "f6_x",
                dict(
                    terms=[dict(source="f4_x", scale=0.5), dict(source="f7_x", scale=0.5)],
                    offset=-2.5,
                ),
            ),
        ],
        10: [
            (
                "feature 4 X to opposite of feature 5 X",
                "f4_x",
                dict(source="f5_x", scale=-1, offset=0),
            ),
            (
                "feature 1 depth to half plate thickness",
                "f1_recess",
                dict(source="thickness", scale=0.5, offset=0),
            ),
        ],
    }
    for row in inputs():
        if row["suite"] != "new12_labelled" or row["layout"] not in specs:
            continue
        q = row["request"]
        prompt = row["text"]
        for command, key, link in specs[row["layout"]]:
            del q["parameters"][key]
            q["relations"][key] = link
            prompt += " Then link " + command + "."
        yield row | dict(suite="new12_formulas", text=prompt)
        yield row | dict(suite="new12_conflict", text=prompt[:-1] + " plus 1 mm.", request=None)
