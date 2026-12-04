"""An eight-feature plate with cross-row references, two-source placement and reviewed repair."""

import argparse
import json
from pathlib import Path
from . import cad_request, chat12, dialog11, gen12, repair11, unified_geometry, wording7
from .hybrid_native import require

PART = (
    "Plate 210 x 96 x 12 mm. Hole X -80 Y 28 diameter 10. "
    "Hole X -80 Y opposite of feature 1 diameter same as feature 1. "
    "Window X -38 Y 0 length 30 width 18. "
    "Boss X 4 Y 24 diameter 22 height 6. "
    "Boss X same as feature 4 Y opposite of feature 4 diameter same as feature 4 height same as feature 4. "
    "Pocket X 43 Y 0 diameter 24 depth 5. "
    "Hole X 82 Y same as feature 1 diameter same as feature 1. "
    "Hole X same as feature 7 Y same as feature 2 diameter same as feature 1. "
    "Then link feature 3 X to halfway between feature 1 X and feature 4 X. "
    "Then link feature 4 diameter to twice feature 1 diameter plus 2 mm. "
    "Then link feature 6 diameter to feature 5 diameter plus 2 mm. "
    "Then link feature 6 X to halfway between feature 4 X and feature 7 X."
)
COMMANDS = [
    "Set feature 1 diameter to 11 mm",
    "Set feature 4 height to 7 mm",
    "Could you make the previous dimension 12 mm instead?",
    "Set the pocket depth to 18 mm",
    "/predict-fit 9 0.5",
    "/apply 1",
    "/save",
    "/quit",
]
EDITS = [dict(f1_x=-76, f7_x=78), dict(f1_diameter=9), dict(f1_y=25, f4_y=21, f4_height=4)]


def target():
    q = wording7.reference(
        [
            ("hole", -80, 28, 10),
            ("hole", -80, "-f1_y", "f1_diameter"),
            ("rectangle", -38, 0, 30, 18),
            ("boss", 4, 24, 22, 6),
            ("boss", "f4_x", "-f4_y", "f4_diameter", "f4_height"),
            ("pocket", 43, 0, 24, 5),
            ("hole", 82, "f1_y", "f1_diameter"),
            ("hole", "f7_x", "f2_y", "f1_diameter"),
        ]
    )
    q["parameters"].update(width=210, depth=96, thickness=12)
    for key in ["f3_x", "f4_diameter", "f6_diameter", "f6_x"]:
        del q["parameters"][key]

    def midpoint(a, b):
        return dict(terms=[dict(source=k, scale=0.5) for k in (a, b)], offset=0)

    q["relations"].update(
        f3_x=midpoint("f1_x", "f4_x"),
        f6_x=midpoint("f4_x", "f7_x"),
        f4_diameter=dict(source="f1_diameter", scale=2, offset=2),
        f6_diameter=dict(source="f5_diameter", scale=1, offset=2),
    )
    return q


def build(root, native=False):
    a = cad_request.propose(PART, "gen12")
    require(
        not a["clarification"] and gen12.replay(a) == a["request"] == target(),
        "Unexpected initial interpretation",
    )
    cad_request.review(a, root / "initial")
    commands = iter(COMMANDS)
    state = chat12.run(dialog11.start(a["request"]), root / "chat", lambda _: next(commands))
    require(
        [h["status"] for h in state["history"]] == ["applied"] * 3 + ["refused", "applied"]
        and state["history"][2]["route"] == "neural",
        "Unexpected edit interpretation",
    )
    require(dialog11.load(root / "chat/turn-005/session.json") == state, "Replay mismatch")
    refused = dialog11.load(root / "chat/turn-004/session.json")
    nearest = repair11.suggest(refused, 9, 0.5)
    (root / "nearest.json").write_text(json.dumps(nearest, indent=2, allow_nan=False) + "\n")
    expected = target()
    expected["parameters"].update(
        f1_diameter=12, f4_height=7, f6_recess=nearest["choices"][0]["value_mm"]
    )
    require(dialog11.reviewed(state) == expected, "Review the selected correction")
    if native:
        report = unified_geometry.export(expected | dict(edits=EDITS), root / "native")
        require(report["ok"], "Native export failed")
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--native", action="store_true")
    a = p.parse_args()
    build(a.output, a.native)
