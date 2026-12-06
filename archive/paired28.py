"""Paired project-level uncertainty for completed Gen-28 CAD comparisons."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .organic16_mesh import check


def values(row, key):
    score = row["scores"].get(key)
    if score is None:
        return [0, 0, 0, 0.0]
    return [1, int(score["same_genus"]), int(score["sections"] == 8), score["iou"]]


def compare(rows, draws=10000):
    check(rows and len({r["project"] for r in rows}) == len(rows), "empty or repeated projects")
    check(draws >= 100, "insufficient bootstrap draws")
    before, after = [np.array([values(r, k) for r in rows]) for k in ("previous", "selected")]
    delta = after - before
    rng = np.random.default_rng(2805)
    means = np.empty((draws, 4))
    # Sample the same project for both systems and all metrics in each draw.
    for start in range(0, draws, 128):
        block = means[start : start + 128]
        block[:] = delta[rng.integers(len(rows), size=(len(block), len(rows)))].mean(1)
    metrics = {}
    for j, name in enumerate(("returned", "same_genus", "exact_profiles", "iou")):
        wins = int((delta[:, j] > 0).sum())
        losses = int((delta[:, j] < 0).sum())
        metrics[name] = dict(
            previous=float(before[:, j].mean()),
            selected=float(after[:, j].mean()),
            change=float(delta[:, j].mean()),
            wins=wins,
            losses=losses,
            ties=len(rows) - wins - losses,
            interval95=np.quantile(means[:, j], [0.025, 0.975]).tolist(),
            sign_p=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
        )
    return dict(projects=len(rows), seed=2805, draws=draws, metrics=metrics)


def load(roots):
    rows = []
    settings = None
    for root in roots:
        manifest = json.loads((root / "manifest.json").read_text())
        check(
            manifest["schema"] == "formacad.benchmark28.v1" and manifest["index"] is not None,
            "expected real project benchmark",
        )
        config = [manifest[k] for k in ("weights", "implementation", "curve_timeout")]
        check(settings is None or settings == config, "mixed implementations or checkpoints")
        settings = config
        count = json.loads((root / "summary.json").read_text())["projects"]
        rows.extend(
            json.loads((root / f"case-{i:03}/score.json").read_text()) for i in range(count)
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = compare(load(args.roots))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
