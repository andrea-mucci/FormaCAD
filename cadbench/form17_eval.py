"""Round-trip every radial family and a dimension edit through OCCT, STEP and STL."""

import argparse
import json
from pathlib import Path

from .form17 import build
from .multi17_shapes import CLASSES, dimensions


def run(out):
    out.mkdir(parents=True)
    rows = []
    for profile, aspect, texture in CLASSES:
        key = "-".join((profile, aspect, texture))
        width, height = dimensions(aspect, 3)
        recipe = dict(
            profile=profile,
            texture=texture,
            width_mm=width,
            height_mm=height,
            relief=0.13,
            phase=0.0,
            sectors=24,
        )
        initial = build(recipe, out / key)
        edited = json.loads((out / key / "recipe.json").read_text())
        edited["height_mm"] *= 1.25
        after = build(edited, out / (key + "-edited"))
        before, changed = (x["geometry"] for x in (initial, after))
        for i, scale in enumerate((1, 1, 1.25)):
            if abs(changed["extent_mm"][i] - before["extent_mm"][i] * scale) > 1e-6:
                raise ValueError("Dimension edit mismatch")
        if abs(changed["volume_mm3"] / before["volume_mm3"] - 1.25) > 1e-7:
            raise ValueError("Volume edit mismatch")
        rows.append(dict(shape=key, faces=before["faces"], height_ratio=1.25))
    report = dict(
        scope="Procedural geometry round trips, independent of retrieval. Each edit increases height by 25 percent.",
        initial_passed=len(rows),
        edits_passed=len(rows),
        rows=rows,
    )
    (out / "forms.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
