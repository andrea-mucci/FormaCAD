"""Benchmark isolated Gen-31 recovery on tilted scalloped plates with round holes."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from scipy.spatial.transform import Rotation

from . import generate31, loft19_eval, organic16 as o, profile31, sections23, segment31
from .organic16_mesh import check, targets


def plate(index, blind=False):
    rng = np.random.default_rng(31000 + index)
    angle = np.arange(96) * np.pi / 48
    radius = rng.uniform(25, 32) * (1 + rng.uniform(0.10, 0.19) * np.cos((3 + index % 4) * angle))
    outline = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    height = rng.uniform(5, 14)
    shape = cq.Workplane("XY").polyline(outline.tolist()).close().extrude(height)
    count = 1 + index % 4 if blind else index % 5
    if count:
        phase = np.arange(count) * 2 * np.pi / count + rng.uniform(0, 2 * np.pi)
        centers = 12 * np.c_[np.cos(phase), np.sin(phase)]
        shape = (
            shape.faces(">Z")
            .workplane()
            .pushPoints(centers.tolist())
            .hole(rng.uniform(6, 10), depth=height * 0.6 if blind else None)
        )
    # Weld roundoff at coincident OCCT seam vertices before rigid placement.
    tri = loft19_eval.triangles(shape.val()).round(9)
    return tri @ Rotation.random(random_state=rng).as_matrix() + rng.uniform(-40, 40, 3), count


def evaluate(index, blind, model):
    tri, count = plate(index, blind)
    obs = targets(tri)[1]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        decision, mesh = generate31.recover(obs, root, model)
        detail = decision["attempts"]["profile"]
        row = dict(
            intermediate=decision.get("reason") == "possible pocket or step between opposing faces",
            preview_pass=bool(detail["candidate"]),
            returned=decision["candidate"] == "profile",
            other=decision["candidate"] not in (None, "profile"),
            correct=False,
            edited=False,
            iou=0.0,
            other_iou=0.0,
        )
        if row["other"]:
            row["other_iou"] = loft19_eval.compare(tri, {"fit": mesh}, 96)["fit"]["iou"]
        if row["returned"]:
            expected = 0 if blind else count
            row["correct"] = decision["tunnels"] == expected
            row["iou"] = loft19_eval.compare(tri, {"fit": mesh}, 96)["fit"]["iou"]
            recipe = json.loads((root / "recipe.json").read_text())
            original = profile31.build(recipe).Volume()
            recipe["height_mm"] *= 1.2
            edited = generate31.rebuild(recipe, root / "edited.step")
            row["edited"] = bool(
                sections23.genus(edited) == decision["tunnels"]
                and np.isclose(edited.Volume(), 1.2 * original)
            )
        return row


def summarize(rows):
    n = sum(r["returned"] for r in rows)
    total = sum(r["iou"] for r in rows)
    other = [r["other_iou"] for r in rows if r["other"]]
    return dict(
        cases=len(rows),
        intermediate_plane_vetoes=sum(r["intermediate"] for r in rows),
        before_view_check=sum(r["preview_pass"] for r in rows),
        profiles=n,
        other_family=len(other),
        mean_other=sum(other) / len(other) if other else None,
        correct_tunnels=sum(r["correct"] for r in rows),
        verified_edits=sum(r["edited"] for r in rows),
        mean_all=total / len(rows),
        mean_returned=total / n if n else None,
    )


SUITES = [
    ("through", False, range(20)),
    ("blind", True, range(40, 44)),
    ("fresh_blind", True, range(60, 68)),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segment", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    check(not args.output.exists(), "choose fresh output")
    model = segment31.load(args.segment) if args.segment else None
    results = dict(weighted=model is not None)
    for name, blind, indices in SUITES:
        rows = []
        for i in indices:
            rows.append(evaluate(i, blind, model))
            print(name, i, rows[-1], flush=True)
        results[name] = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    o.write(args.output, results)


if __name__ == "__main__":
    main()
