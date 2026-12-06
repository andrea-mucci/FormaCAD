"""Isolate analytic recovery after an abstention, including unsupported curved controls."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from . import loft19_eval, organic16 as o, repair29, sweeps29
from .organic16_mesh import targets


def run(output, count):
    if count < 1:
        raise ValueError("empty study")
    output.mkdir(parents=True)
    report = {}
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        base = Path(tmp)
        o.write(base / "decision.json", dict(candidate=None, genus={}))
        for label in ("circular_ring", "varying_sweep"):
            values = []
            for i in range(count):
                r = sweeps29.recipe(i, True)
                if label == "circular_ring":
                    r.update(angle_deg=360.0, aspect=1.0, bend=0.0, taper=0.0)
                tri = sweeps29.mesh(r)
                dest = output / f"{label}-{i:03}"
                decision, meshes = repair29.repair(targets(tri)[1], base, dest)
                o.write(dest / "reference-recipe.json", r)
                key = decision["candidate"]
                if key:
                    score = loft19_eval.compare(tri, {key: meshes[key]}, 96)[key]
                    values.append(
                        (score["iou"], decision["genus"][key] == int(r["angle_deg"] == 360))
                    )
                    o.write(dest / "score.json", score)
            report[label] = dict(
                projects=count,
                returned=len(values),
                correct_tunnels=sum(int(g) for _, g in values),
                mean_returned_iou=float(np.mean([v for v, _ in values])) if values else None,
            )
    o.write(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.output, args.count)
