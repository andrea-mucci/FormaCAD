"""Post-training AI-written stress test on the same nine known target layouts."""

import json
from . import bench11, long11_cases, wording11

# One free rewrite per layout, written after seeing the template scores.
# No model or decoding changes are selected on these requests.
TEXTS = [
    "Start with a boss 18 across and 5 high at (-57, 8). Drill a 10 mm hole at X -16, keeping it level with the boss in Y. The window is 22 long and 13 wide at X 19. Mirror its Y from the hole. Finish with a pocket at (59, 3), 4 deep, following the boss diameter.",
    "I need a window at (-51,-4), length 19 and width 12. Put a round pocket at (-17,3), diameter 17, depth 4. Add another pocket at X 17 with diameter 13. Give it the opposite Y and the same depth as the first pocket. At X 51 add a window 16 wide. Have it follow the first window for length and Y.",
    "Hole X -61 Y 6 diameter 9. Boss X -22 Y 1 diameter 15 height 6. Add another boss at X 22. Its Y should track the first hole. Copy the diameter and height of the previous boss. For the final hole at X 61, keep the first hole diameter and negate its Y.",
    "Cut a 16 mm pocket 3 deep at (-72,6), then an 11 mm through hole at (-34,-4). Center a window on X zero with Y following the hole, length 18 and width 15. Raise a boss 5 high at X 35, opposite the window in Y and matching the pocket diameter. At X 71 cut a pocket that follows the boss Y, the hole diameter and the first pocket depth.",
    "Window X -70 Y -6 length 20 width 13. Window X -36 Y 9 length 16 width 14. Hole X 1 diameter 10. Window X 37. Boss X 73 diameter 18 height 7. Link feature 3 Y to feature 1. Give feature 4 the Y and width of feature 2 but the length of feature 1. Set feature 5 Y opposite of feature 3.",
    "Put a boss at (-74,-8), diameter 17 and height 4. Add a pocket at (-37,4), diameter 15 and depth 5. Drill an 8 mm hole at X 0 with Y opposite of feature 2. Add a pocket at X 37 with Y same as feature 1, diameter same as feature 2 and depth same as feature 2. Add a boss at X 74 with Y same as feature 3, diameter same as feature 1 and height same as feature 1.",
    "Going left to right I want a hole, window, pocket, boss, hole and window. Their X positions are -88, -54, -19, 19, 54 and 88. The first three Y values are -5, 5 and 7. The boss follows the first window Y. The second hole reverses the boss Y and the final window follows that hole Y. Both holes share diameter 8. Both windows share length 17 and width 12. Link the boss diameter to the 19 mm pocket. The pocket is 4 deep and the boss is 6 high.",
    "Six circular pockets. The first is at (-90,7), diameter 14 and depth 3. The second is at (-53,6), diameter 17 and depth 5. The third is at X -18 with Y opposite the second, diameter 12 and depth tied to the first. The fourth is at X 18 and borrows Y from one, diameter from three and depth from two. The fifth is at X 53 with Y from four, diameter from two and depth 4. The sixth is at X 90, reversing the fifth Y, taking diameter from one and depth from three.",
    "Boss at X -89 Y 4, diameter 16, height 5. Hole at X -55 Y -7, diameter 10. Window at X -18, Y same as feature 2, length 21, width 13. Window at X 18, Y opposite of feature 3, length same as feature 3, width 16. Hole at X 55, Y same as feature 4, diameter same as feature 2. Boss at X 89, Y opposite of feature 1, diameter same as feature 1, height same as feature 1.",
]


def inputs():
    layouts = [r for r in long11_cases.inputs() if r["suite"] == "long_labelled"]
    for row, text in zip(layouts, TEXTS, strict=True):
        prefix = row["text"].split(". ", 1)[0]
        yield row | dict(suite="long_rewrite", text=prefix + ". " + text)


def run():
    rows = [wording11.evaluate(r) for r in inputs()]
    return dict(
        scope="Post-training AI rewrites of the same nine layouts",
        weights=bench11.weights(),
        totals=wording11.summary(rows),
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
