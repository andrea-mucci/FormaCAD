"""Controlled missing-opening repairs and blind-pocket negative controls on all axes."""

import argparse
import os
from pathlib import Path

import cadquery as cq
import numpy as np

from . import benchmark33, generate33, hull32, loft19_eval, organic16 as o, repair29
from .organic16_mesh import check, targets


def run(output):
    output.mkdir(parents=True)
    rng = np.random.default_rng(3301)
    rows = []
    for i in range(18):
        axis = i % 3
        blind = i >= 12
        center = rng.uniform(-45, 45, 3)
        size = rng.uniform(35, 55, 3)
        box = cq.Solid.makeBox(*size, tuple(center - size / 2))
        base = output / f"base-{i}"
        base.mkdir()
        recipe = hull32.infer(targets(loft19_eval.triangles(box))[1])
        hull32.export(recipe, base / "part.step")
        o.write(base / "recipe.json", recipe)
        o.write(base / "decision.json", dict(candidate="hull"))
        start = center + rng.uniform(-4, 4, 3)
        start[axis] = center[axis] if blind else center[axis] - size[axis]
        direction = np.eye(3)[axis]
        if (i // 3) % 2:
            tool = cq.Solid.makeCylinder(6, 120, tuple(start), tuple(direction))
        else:
            dims = np.roll([120, 12, 9], axis)
            tool = cq.Solid.makeBox(*dims, tuple(start - dims / 2 + 60 * direction))
        truth = loft19_eval.triangles(box.cut(tool))
        dest = output / f"case-{i}"
        choice = generate33.select(targets(truth)[1], base, dest)["candidate"]
        before = benchmark33.measure(truth, base)
        after = benchmark33.measure(truth, dest)
        if choice == "cuts":
            check(benchmark33.exercise(dest, choice) == "passed", "edit failed")
            # Bound unintended removal outside a local box around the intended opening.
            prior = repair29.reopen(base / "part.step")
            result = repair29.reopen(dest / "part.step")
            keepout = cq.Solid.makeBox(
                *np.roll([240, 18, 18], axis), tuple(start - np.roll([120, 9, 9], axis))
            )
            check(
                abs(prior.cut(keepout).Volume() - result.cut(keepout).Volume())
                < 1e-6 * prior.Volume(),
                "material changed outside local window",
            )
        rows.append(dict(axis=axis, blind=blind, choice=choice, before=before, after=after))
    positive = [r for r in rows if not r["blind"]]
    controls = [r for r in rows if r["blind"]]
    summary = dict(
        missing=len(positive),
        blind=len(controls),
        false_cuts=sum(r["choice"] == "cuts" for r in controls),
        repairs=sum(r["choice"] == "cuts" for r in positive),
        matching_tunnels=sum(r["after"]["same_genus"] for r in positive),
        **{
            k + "_iou": float(np.mean([r[k]["iou"] for r in positive])) for k in ("before", "after")
        },
    )
    o.write(output / "rows.json", rows)
    o.write(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    print(run(parser.parse_args().output))
