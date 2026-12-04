"""Demonstrate joint generation, a failed hypothetical edit and two review decisions."""

import argparse
from pathlib import Path

from . import cad_request, gen6, unified_geometry
from .hybrid_native import require

PATTERN = (
    "Start with a plate 180 x 150 x 10 mm, then cut a rectangular window at X -30 mm "
    "and Y -18 mm with length 16 mm and width 12 mm, then make a row from feature 1 "
    "along Y, 3 positions altogether with pitch 16 mm, then bevel the top outside rim by 2 mm."
)
CHOICE = PATTERN.replace("top outside", "top or bottom outside")
DIRECT = (
    "Stock size 115 mm in width, 80 mm in depth and 12 mm in height. A slot parallel to X "
    "should be 6 mm across and 24 mm long, its midpoint at X -24 mm, Y 6 mm."
)
EDITS = [
    dict(pitch_y=20),
    dict(f1_width=10),
    dict(finish_size=3),
    dict(f1_length=24),
    dict(f1_y=-32, pitch_y=32, f1_width=18, finish_size=1),
]


def build(root):
    model = gen6.load()
    design = model.inspect(PATTERN)
    require(
        design["route"] == "whole6"
        and not design["clarification"]
        and gen6.replay(design) == design["request"],
        "Expected a complete replayable program",
    )
    require(
        not design["feedback"]["check"]["ok"] and design["request"]["parameters"]["pitch_y"] == 16,
        "Expected a failed trial with original pitch preserved",
    )
    choice = model.inspect(CHOICE)
    require(
        choice["clarification"]["required"] and len(choice["candidates"]) == 2,
        "Expected two finishes",
    )
    direct = model.inspect(DIRECT)
    require(
        direct["policy"]["learned"]["decision"] == "resolve" and not direct["clarification"],
        "Expected learned slot selection",
    )
    for name, a in [("pattern", design), ("choice", choice), ("direct", direct)]:
        cad_request.review(a, root / name)
    export = unified_geometry.export(design["request"] | dict(edits=EDITS), root / "demo")
    require(export["ok"], "Export failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
