"""Reproduce a long design, a contextual edit and an explicitly accepted correction."""

import argparse
from pathlib import Path
from . import cad_request, chat11, dialog11, gen11, model11_data, unified_geometry
from .hybrid_native import require

PART = model11_data.PART
COMMANDS = [
    "Set the hole Y to -8 mm",
    "Set the boss height to 6 mm",
    "Could you make the previous dimension -12 mm instead?",
    "Link the boss diameter to twice the hole diameter plus 1 mm",
    "Link the window X to halfway between the hole X and the pocket X minus 2 mm",
    "Set the pocket depth to 10 mm",
    "/fit 2 0.5",
    "/apply 1",
    "/save",
    "/quit",
]
EDITS = [dict(f1_y=11), dict(f1_diameter=12), dict(f1_x=-60, f3_x=18)]


def target():
    q = model11_data.target()
    q["parameters"].update(f1_y=-12, f4_height=6, f3_recess=9.5)
    del q["parameters"]["f2_x"]
    q["relations"].update(
        f4_diameter=dict(source="f1_diameter", scale=2, offset=1),
        f2_x=dict(
            terms=[dict(source="f1_x", scale=0.5), dict(source="f3_x", scale=0.5)], offset=-2
        ),
    )
    return q


def conversation(request, root):
    require(request == model11_data.target(), "Unexpected initial design")
    commands = iter(COMMANDS)
    result = chat11.run(dialog11.start(request), root, lambda _: next(commands))
    rows = result["history"]
    require(
        [r["status"] for r in rows] == ["applied"] * 5 + ["refused", "applied"]
        and rows[2]["route"] == "neural",
        "Unexpected edit interpretation",
    )
    require(dialog11.reviewed(result) == target(), "Unexpected final graph")
    require(dialog11.load(root / "turn-007/session.json") == result, "Session replay mismatch")
    return result


def build(root, native=False):
    a = cad_request.propose(PART, "gen11")
    require(not a["clarification"] and gen11.replay(a) == a["request"], "Review initial proposal")
    cad_request.review(a, root / "initial")
    result = conversation(a["request"], root / "chat")
    if native:
        export = unified_geometry.export(result["request"] | dict(edits=EDITS), root / "native")
        require(export["ok"], "Native export failed")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--native", action="store_true")
    args = p.parse_args()
    build(args.output, args.native)
