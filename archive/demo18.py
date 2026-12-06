"""Reproduce the public reconstruction benchmark without community files."""

import argparse
import json
from pathlib import Path
import numpy as np
from . import multi17_shapes as shapes, organic16_mesh as surface, revolve18 as r


def run(out):
    out.mkdir(parents=True)
    rows = []
    for key in shapes.CLASSES:
        _, arrays = surface.targets(shapes.mesh(*key, 3))
        recipe, fit = r.fit(arrays["points_mm"])
        name = "-".join(key)
        row = dict(
            shape=name,
            envelope=fit["envelope"]["mean_fraction"],
            cylinder=fit["cylinder"]["mean_fraction"],
        )
        if name in ("pear-tall-smooth", "hourglass-balanced-fluted"):
            destination = out / name
            row["checks"] = len(r.export(recipe, destination, native=True)["native_checks"])
            row["reverse_sample_gap_fraction"] = r.reverse_gap(
                arrays["points_mm"], fit, destination / "part.stl"
            )
        rows.append(row)
    result = dict(
        scope="Synthetic upright profiles. Distances are fractions of the training box diagonal. Only two examples exercise native export and its independent edits.",
        count=len(rows),
        better_than_cylinder=sum(x["envelope"] < x["cylinder"] for x in rows),
        median_envelope=float(np.median([x["envelope"] for x in rows])),
        median_cylinder=float(np.median([x["cylinder"] for x in rows])),
        rows=rows,
    )
    (out / "recovery.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print({k: v for k, v in run(parser.parse_args().output).items() if k != "rows"})
