"""Export a conversational request and check an edit that moves both features."""

import argparse
from pathlib import Path

from . import cad_request, gen8, unified_geometry
from .hybrid_native import require

PART = (
    "Plate 124 x 72 x 9 mm. Put a 10 mm through hole at (-32, 6). "
    "Then make a window at X 26, Y same as the first, length 18, width 12."
)
EDITS = [dict(f1_y=-11), dict(f1_diameter=14, f2_length=22), dict(width=136, f1_y=15, f2_width=9)]


def build(root):
    design = gen8.load().inspect(PART)
    r = design["request"]
    require(
        design["route"] == "model8"
        and not design["clarification"]
        and gen8.replay(design) == r
        and r.get("relations") == dict(f2_y=dict(source="f1_y", scale=1, offset=0))
        and r["parameters"]
        == dict(
            width=124,
            depth=72,
            thickness=9,
            f1_x=-32,
            f1_y=6,
            f1_diameter=10,
            f2_x=26,
            f2_length=18,
            f2_width=12,
        ),
        "Unexpected conversational interpretation",
    )
    cad_request.review(design, root / "linked")
    result = unified_geometry.export(r | dict(edits=EDITS), root / "demo")
    require(result["ok"], "Failed native export")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
