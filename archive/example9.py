"""Export a design whose final sentences assign dimensions across three features."""

import argparse
from pathlib import Path

from . import cad_request, gen9, unified_geometry, wording7
from .hybrid_native import require

PART = (
    "Plate 146 x 78 x 10 mm. Put a 12 mm through hole at (-36, 7). "
    "Add a window X 0 length 18 width 12. Raise a boss X 36 height 5. "
    "For the window, Y linked to the hole. Set the boss Y opposite of the hole. "
    "Link the boss diameter to the hole."
)
EDITS = [dict(f1_y=-12), dict(f1_diameter=16), dict(f2_x=4, f1_y=14, f3_height=7)]


def target():
    r = wording7.reference(
        [
            ("hole", -36, 7, 12),
            ("rectangle", 0, "f1_y", 18, 12),
            ("boss", 36, "-f1_y", "f1_diameter", 5),
        ]
    )
    r["parameters"].update(width=146, depth=78, thickness=10)
    return r


def build(root):
    design = gen9.load().inspect(PART)
    require(
        design["route"] == "model9"
        and not design["clarification"]
        and gen9.replay(design) == design["request"] == target(),
        "Unexpected cross-feature interpretation",
    )
    cad_request.review(design, root / "linked")
    result = unified_geometry.export(design["request"] | dict(edits=EDITS), root / "demo")
    require(result["ok"], "Failed native export")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
