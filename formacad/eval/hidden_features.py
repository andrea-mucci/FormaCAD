"""Supplementary challenge after mixed confirmation. The original arm motivated the local screen."""

import argparse
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np

from formacad.data import camera, opposing, private_io
from formacad.inspect.reconstruct import preview
from formacad.kernel import pedestal
from formacad.kernel.axial_program import require


def observe(shape, seed):
    vertices, faces = shape.tessellate(0.012, 0.11)
    triangles = np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)]
    both = opposing.capture_triangles(triangles, seed)[1]
    return {key: both[key] for key in camera.CAMERA_FIELDS}


def challenge(index, fresh=False):
    seed = (5370000 if fresh else 5360000) + index
    rng = np.random.default_rng(seed)
    center = rng.uniform(-25, 25, 3).tolist()
    x, y, z = center
    width = rng.uniform(65, 90)
    program = dict(
        schema=pedestal.SCHEMA,
        center=center,
        width=width,
        height=50.0,
        lower_height=25.0,
        upper_diameter=width * 0.55,
    )
    solid = pedestal.build(program)
    # Keep exterior surfaces identical for the sealed cavity. The third case
    # deliberately exposes an opening several pixels across on the upper tier.
    sealed = solid.cut(cq.Solid.makeSphere(6, (x, y, z - 12), angleDegrees1=-90))
    drilled = solid.cut(cq.Solid.makeCylinder(4, 15, (x, y, z + 12)))
    if fresh:
        radius = (1, 2, 4)[index % 3]
        angle = rng.uniform(0, 2 * np.pi)
        dx, dy = width * 0.11 * np.array([np.cos(angle), np.sin(angle)])
        length = 55 if index // 3 % 2 else 12
        drilled = solid.cut(
            cq.Solid.makeCylinder(radius, length, (x + dx, y + dy, z + 26 - length))
        )
    require(
        all(
            shape.isValid() and len(shape.Solids()) == 1 and shape.Volume() < solid.Volume()
            for shape in (sealed, drilled)
        ),
        "invalid challenge",
    )
    results = {}
    for name, shape in (("solid", solid), ("sealed", sealed), ("drilled", drilled)):
        obs = observe(shape, seed + 1000)
        try:
            preview(obs, dict(field="height", delta_mm=1.0))
            proposed = True
        except ValueError:
            proposed = False
        results[name] = dict(camera=camera.camera_digest(obs), proposed=proposed)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not args.verify:
        private_io.private_output(args.output)
    rows = [challenge(i, args.fresh) for i in range(48 if args.fresh else 24)]
    summary = dict(
        attempted_per_condition=len(rows),
        identical_sealed=sum(row["solid"]["camera"] == row["sealed"]["camera"] for row in rows),
        proposed={name: sum(row[name]["proposed"] for row in rows) for name in rows[0]},
    )
    if args.fresh:
        summary["false_by_diameter_and_depth"] = {
            f"{diameter}mm_{depth}": sum(row["drilled"]["proposed"] for row in rows[offset::6])
            for offset, (diameter, depth) in enumerate(
                (d, k) for k in ("blind", "through") for d in (2, 4, 8)
            )
        }
    private_io.study_results(args.output, rows, summary, verify=args.verify)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
