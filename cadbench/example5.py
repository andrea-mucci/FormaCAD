"""Build three offline reviews and export a neural sketch pattern with parametric edits."""

import argparse
from pathlib import Path

from . import cad_request, gen4, gen5, unified_geometry
from .hybrid_native import require

PATTERN = (
    "Plate 180 x 150 x 10 mm. "
    "Cut a rectangular window at X -30 mm and Y -20 mm with length 16 mm and width 12 mm. "
    "Tile feature 1 in 3 columns and 2 rows with X spacing 30 mm and Y spacing 35 mm. "
    "On the upper outside edges apply a 2 mm bevel."
)
CLEAR = (
    "Make a rectangular base: 150mm wide, depth 9.7 cm, thickness of 12mm. "
    "Use a slot along X Y=-0.1cm, width of 5 mm, length 2 cm, +24 mm on X. "
    "Make a horizontal through slot: Y=+2cm, width=6 mm, length of 14mm, X of -26mm."
)
CHOICE = PATTERN.replace("upper outside", "top or bottom outside")
EDITS = [
    dict(pitch_x=38),
    dict(pitch_y=42),
    dict(f1_width=15),
    dict(finish_size=3),
    dict(f1_x=-40, pitch_x=40, f1_length=19, finish_size=1),
]


def build(root):
    parser = gen5.load()
    design = parser.inspect(PATTERN)
    require(
        [t["source"] for t in design["neural_operations"]] == ["neural"] * 3
        and gen4.replay(design) == design["request"],
        "Expected three replayable neural operations",
    )
    clear = parser.inspect(CLEAR)
    choice = parser.inspect(CHOICE)
    require(
        clear["policy"]["action"] == "resolve" and not clear["clarification"],
        "Expected direct review",
    )
    require(choice["clarification"] and len(choice["candidates"]) == 2, "Expected two rim options")
    for name, a in [("pattern", design), ("direct", clear), ("choice", choice)]:
        cad_request.review(a, root / name)
    export = unified_geometry.export(design["request"] | dict(edits=EDITS), root / "demo")
    require(export["ok"], "Export failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
