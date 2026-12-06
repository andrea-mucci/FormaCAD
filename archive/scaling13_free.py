"""Small post-freeze, assistant-written language probes with independently specified targets."""

from collections import Counter
import json

import torch

from . import scaling13 as s, wording7


# Each tuple pairs a concise engineering note with a less structured request.
# These are evaluation fixtures only. Neither version is human-authored.
PAIRS = [
    (
        (176, 82, 11),
        [
            ("hole", -61, -9, 8),
            ("boss", -23, "f1_y", 14, 5),
            ("rectangle", 19, 8, 21, 13),
            ("pocket", 62, "-f3_y", 17, 4),
        ],
        "Plate 176 x 82 x 11 mm. Hole diameter 8 x -61 y -9. Boss x -23 y same as feature 1 height 5 diameter 14. Window length 21 width 13 x 19 y 8. Pocket x 62 y opposite of feature 3 diameter 17 depth 4.",
        "I'm laying out a plate 176 by 82 by 11 mm. Drill an 8 mm hole at (-61,-9). Put a boss at X -23 and tie its Y to the hole's Y. Make it 14 across and 5 tall. Open a window 21 long by 13 wide at (19,8). The pocket should be 17 across and 4 deep, at X 62 with Y tracking the negative of the window's Y.",
    ),
    (
        (193, 77, 12),
        [
            ("pocket", 68, 7, 20, 5),
            ("hole", 22, -5, 11),
            ("hole", -22, 6, "f2_diameter"),
            ("boss", -66, 4, 16, 8),
        ],
        "Make the plate 193 wide, 77 deep and 12 thick in mm. A pocket at (68,7), depth 5, diameter 20. Hole at (22,-5), diameter 11. Hole at (-22,6), diameter matching the second. Boss at (-66,4), diameter 16, height 8.",
        "Going right to left on a 193 x 77 x 12 mm plate, I'd like a pocket 5 deep and 20 across centred at (68,7), then an 11 diameter hole at (22,-5). Cut another hole at (-22,6) and keep its diameter equal to that of the previous hole. Finally raise a 16 diameter boss by 8 at (-66,4).",
    ),
    (
        (218, 85, 13),
        [
            ("rectangle", -80, 6, 20, 10),
            ("boss", -41, 0, 13, 7),
            ("hole", 0, -10, 9),
            ("pocket", 39, 11, 15, 4),
            ("rectangle", 79, "f1_y", "f1_length", 12),
        ],
        "Plate 218 x 85 x 13 mm. Window x -80 y 6 length 20 width 10. Boss x -41 y 0 diameter 13 height 7. Hole x 0 y -10 diameter 9. Pocket x 39 y 11 diameter 15 depth 4. Window x 79 y linked to feature 1 length linked to feature 1 width 12.",
        "For a plate 218 mm wide and 85 mm deep, use 13 mm stock. From the centre, cut a through window 20 long and 10 wide at (-80,6). Add a boss 7 tall and 13 across at (-41,0). I need a 9 mm hole at (0,-10) and a round pocket 15 across, 4 deep at (39,11). Finish with a second window at X 79, width 12. Link its Y and length to the corresponding dimensions of the first window.",
    ),
    (
        (184, 90, 14),
        [
            ("boss", -60, 10, 12, 6),
            ("pocket", -20, -7, 16, 5),
            ("boss", 20, 3, 12, "f1_height"),
            ("hole", 60, "-f1_y", 10),
        ],
        "Plate 184 x 90 x 14 mm. Boss diameter 12 height 6 at (-60,10). Pocket diameter 16 depth 5 at (-20,-7). Boss diameter 12 height tied to the first at (20,3). Hole diameter 10 x 60 y opposite of the first.",
        "All dimensions in mm. My plate is 184 across and 90 deep with thickness 14. I want a boss at (-60,10), 12 in diameter and 6 tall. Sink a pocket 5 deep at (-20,-7) with diameter 16. At (20,3) make another boss with its own diameter of 12 but tie its height to the first boss. The last feature is a hole of diameter 10 at X 60. Its Y should always be the negative of the first boss's Y.",
    ),
]


def run():
    torch.set_num_threads(1)
    rows = []
    train = {s.keys.graph_key(row["request"]) for row in s.data.public_rows()}
    for i, (stock, layout, *texts) in enumerate(PAIRS):
        q = wording7.reference(layout)
        q["parameters"].update(zip(("width", "depth", "thickness"), stock, strict=True))
        s.require(s.keys.graph_key(q) not in train, "Repeated training graph")
        edit = s.scaling11.geometry(dict(request=q))
        for suite, text in zip(("note", "conversational"), texts, strict=True):
            row = dict(pair=i, suite=suite, request=q, text=text, edit=edit)
            rows.append(
                row
                | dict(
                    scores={k: s.scaling12.evaluate(row, *args) for k, args in s.READERS.items()}
                )
            )
    return dict(
        scope="Assistant-written paired examples authored after freezing inference. Four graphs, each checked before and after an edit. Exact graph plus replay. No human evaluation.",
        weights={path.name: s.scaling12.digest(path) for _, path, _ in s.READERS.values()},
        totals={
            suite: {
                k: dict(Counter(r["scores"][k] for r in rows if r["suite"] == suite))
                for k in s.READERS
            }
            for suite in ("note", "conversational")
        },
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
