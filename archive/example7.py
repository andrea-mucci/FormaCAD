"""Export an editable linked part and review a separate out-of-bounds repair."""

import argparse
from pathlib import Path

from . import cad_request, gen7, unified_geometry
from .hybrid_native import require

PART = (
    "Plate 140 x 84 x 10 mm. Raise a boss at X -36 mm, Y 8 mm, diameter 16 mm, height 5 mm. "
    "Cut a rectangular window at X 0 mm, Y -8 mm, length 20 mm, width 12 mm. "
    "Drill a hole at X opposite of feature 1, Y same as feature 1, diameter same as feature 1."
)
TIGHT = PART.replace("-36 mm", "-67 mm")
ALLOW = {"f1_x": [-64, -61, -55]}
EDITS = [
    dict(f1_x=-46),
    dict(f1_y=16),
    dict(f1_diameter=20),
    dict(f2_length=25, f2_width=18),
    dict(f1_x=-29, f1_y=-4, f1_diameter=14, f1_height=7, thickness=8),
]


def build(root):
    design = gen7.load().inspect(PART)
    require(
        design["route"] == "whole7"
        and not design["clarification"]
        and gen7.replay(design) == design["request"],
        "Expected one replayable multi-feature program",
    )
    cad_request.review(design, root / "linked")
    repair = gen7.repair_prompt(TIGHT, ALLOW, root / "repair")
    require(repair.get("delta") == {"f1_x": -61}, "Unexpected repair")
    export = unified_geometry.export(design["request"] | dict(edits=EDITS), root / "demo")
    require(export["ok"], "Failed native export")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
