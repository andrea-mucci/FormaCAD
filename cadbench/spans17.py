"""Measure how much instance matching can be explained by aligned bounding proportions."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from . import catalog17, organic16 as o


def proportions(points, masks):
    spans = np.ptp(points, axis=0)
    projected = np.zeros(3)
    for axis, mask in enumerate(masks):
        y, x = np.where(mask)
        o.check(len(x) > 0, "empty projection")
        projected[(axis + 1) % 3] += np.ptp(x) + 1
        projected[(axis + 2) % 3] += np.ptp(y) + 1
    o.check(np.all(spans > 0) and np.all(projected > 0), "missing extent")
    return spans / spans.max(), projected / projected.max()


def evaluate(folder):
    inputs = catalog17.read(folder, "inputs.json")
    clouds = []
    views = []
    for line in (folder / "catalog.jsonl").read_text().splitlines():
        row = json.loads(line)["representative"]
        entry = row["entry"]
        root = folder / inputs[row["dataset"]]["directory"]
        raw = o.blob(root, entry["file"], o.LIMIT)
        o.check(o.digest(raw) == entry["sha256"], "changed arrays")
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            cloud, view = proportions(data["points_mm"], data["mask"])
            clouds.append(cloud)
            views.append(view)
    o.check(
        len(clouds) == catalog17.read(folder, "summary.json")["gallery"] > 0,
        "gallery count mismatch",
    )
    scores = -np.linalg.norm(np.array(clouds)[:, None] - np.array(views)[None], axis=2)
    return dict(
        gallery=len(clouds),
        scope="Untrained normalized XYZ spans. Both representations share the same orientation. This measures instance matching only.",
        points_to_views=catalog17.recall(scores),
        views_to_points=catalog17.recall(scores.T),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    print(json.dumps(evaluate(parser.parse_args().catalog), indent=2))
