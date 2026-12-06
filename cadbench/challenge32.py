"""Exercise the complete checkpoint-free selector on intersecting views and hidden floors."""

import argparse
import os
from pathlib import Path

import cadquery as cq
import numpy as np

from . import benchmark32, generate32, loft19_eval, organic16 as o, region32_eval
from .organic16_mesh import targets


def fixture(i):
    rng = np.random.default_rng(32760 + i)
    family = i % 3
    if family == 0:
        return region32_eval.fixture(i // 3, seed=32790)
    solid = cq.Solid.makeBox(60, 48, 36)
    x, y = rng.uniform(14, 23, 2)
    if family == 1:
        # Two transverse channels at separate heights cannot be recovered by a single extrusion.
        solid = solid.cut(cq.Solid.makeBox(64, 11, 8, (-2, y, 6)))
        solid = solid.cut(cq.Solid.makeBox(10, 52, 9, (x, -2, 21)))
        name = "transverse"
    else:
        # The negative-Z pocket is invisible to all three positive-axis depth cameras.
        solid = solid.cut(cq.Solid.makeBox(19, 16, 18, (x, y, -2)))
        name = "rear_pocket"
    return name, loft19_eval.triangles(solid) + rng.uniform(-75, 75, 3)


def run(output):
    output.mkdir(parents=True)
    rows = []
    for i in range(30):
        family, tri = fixture(i)
        dest = output / f"case-{i:03}"
        decision = generate32.generate(targets(tri)[1], dest)
        score = benchmark32.score(tri, dest)
        if score is not None:
            benchmark32.exercise(dest)
        rows.append(dict(family=family, choice=decision["candidate"], score=score))
    result = {
        k: region32_eval.summary([r["score"] for r in rows if r["family"] == k])
        for k in sorted({r["family"] for r in rows})
    }
    result["all"] = region32_eval.summary([r["score"] for r in rows])
    o.write(output / "rows.json", rows)
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    print(run(parser.parse_args().output))
