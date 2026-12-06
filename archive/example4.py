"""Generate the sketch pattern demo and the separate interactive clarification example."""

import argparse
from pathlib import Path
from . import cad_request, gen4, unified_geometry
from .hybrid_native import require

PLATE = (
    "Plate 160 x 120 x 10 mm. Rectangular through opening, X -40 mm, Y -20 mm, length 20 mm, width 12 mm. "
    "Repeat feature 1 in 3 columns and 2 rows with X pitch 40 mm and Y pitch 40 mm. "
    "Fillet the four outside vertical edges to radius 4 mm."
)
AMBIGUOUS = "Plate 120 x 80 x 8 mm. Horizontal or vertical through slot, X 15 mm, Y 0 mm, length 22 mm, width 5 mm."
PROBE = "Plate width 200 mm, depth 100 mm, thickness 10 mm. Through hole, single, center X -81 mm, center Y 0 mm, diameter 10 mm. Through hole, single, X inset 30 mm from the left or right edge, center Y 0 mm, diameter 10 mm."
EDITS = [
    {"pitch_x": 44},
    {"pitch_y": 34},
    {"f1_length": 16},
    {"f1_width": 24},
    {"finish_size": 7},
    {"f1_x": -45, "pitch_x": 45, "f1_y": -25, "pitch_y": 50},
]


def build(root):
    model = gen4.load()
    a = model.inspect(PLATE)
    require(not a["clarification"] and gen4.replay(a) == a["request"], "Unexpected sketch program")
    cad_request.review(a, root / "example")
    b = model.inspect(AMBIGUOUS)
    require(b["clarification"] and len(b["candidates"]) == 2, "Expected two slot orientations")
    cad_request.review(b, root / "choice")
    probe = model.inspect(PROBE)
    require(
        probe["selection"]["geometry_changed"] and probe["clarification"],
        "Expected geometry to reorder both choices",
    )
    cad_request.review(probe, root / "probe")
    result = unified_geometry.export(a["request"] | dict(edits=EDITS), root / "demo")
    require(result["ok"], "Example export failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
