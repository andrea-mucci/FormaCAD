"""Predict a counterbore grid from edge distances and exercise its live placement."""

import argparse
from pathlib import Path
from . import affine, cad_request, chat11, dialog11, example13, gen14, unified_geometry
from .hybrid_native import require

PART = (
    "Plate 150 x 100 x 10 mm. Use a counterbore, 25 mm from left, 20 mm from bottom, "
    "5 mm pilot, 10 mm mouth, 3 mm deep, 3 columns, x spacing 50, 2 rows, y spacing 60. "
    "Add a horizontal slot, x 0, y 0, length 30, width 7."
)
EDITS = [
    dict(width=160, depth=110),
    dict(f1_left=28, f1_pitch_x=46),
    dict(f1_bottom=22, f1_pitch_y=56, f7_length=34),
]


def run(root, native=False):
    a = cad_request.propose(PART, "gen14")
    q = a["request"]
    require(a["route"] == "advanced14" and gen14.replay(a) == q, "Check the advanced prediction.")
    cad_request.review(a, root / "initial")
    for edit in [{}, *EDITS]:
        p = affine.expand_parameters(q, edit)
        for i in range(6):
            require(
                p[f"f{i + 1}_x"] + p["width"] / 2 == p["f1_left"] + i % 3 * p["f1_pitch_x"],
                "Horizontal edge reference changed",
            )
            require(
                p[f"f{i + 1}_y"] + p["depth"] / 2 == p["f1_bottom"] + i // 3 * p["f1_pitch_y"],
                "Vertical edge reference changed",
            )
    commands = iter(
        ["set plate width to 160 mm", "set parameter f1_pitch_x to 52 mm", "/save", "/quit"]
    )
    state = chat11.run(dialog11.start(q), root / "chat", lambda _: next(commands), mode="gen14")
    require(dialog11.load(root / "chat/turn-002/session.json") == state, "Replay mismatch")
    final = dialog11.reviewed(state)
    require(
        affine.expand_parameters(final)["f6_x"] == 49,
        "Last column did not follow the changed pitch.",
    )
    if native:
        folder = root / "native"
        request = final | dict(edits=[dict(width=170, depth=110), *EDITS[1:]])
        require(unified_geometry.export(request, folder)["ok"], "Native conversion failed.")
        example13.reimport(folder, request)
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--native", action="store_true")
    args = p.parse_args()
    run(args.output, args.native)
