"""Bootstrap paired differences over designs after averaging matched seeds."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from formacad.data.mesh_io import check
from formacad.inspect.adapters import save


def interval(delta):
    check(
        delta.ndim == 2 and np.isfinite(delta).all() and delta.size,
        "expected seed by design matrix",
    )
    mean = delta.mean(0)
    rng = np.random.default_rng(39)
    draws = mean[rng.integers(len(mean), size=(5000, len(mean)))].mean(1)
    return dict(mean=float(mean.mean()), bounds=np.quantile(draws, [0.025, 0.975]).tolist())


def compare(reports):
    check(
        len(reports) >= 2 and len({r["weights"]["connected"] for r in reports}) == len(reports),
        "expected independent runs",
    )
    ids = reports[0]["identities"]
    check(
        all(r["private"] is True and r["identities"] == ids for r in reports),
        "mismatched evaluation",
    )
    out = {}
    for split, indices in ids.items():
        check(len(set(indices)) == len(indices) > 0, "invalid designs")
        result = {}
        for k in ("iou48", "channel_state_accuracy", "wrong"):
            arms = {}
            for name in ("parent", "control", "connected", "swapped"):
                values = np.asarray(
                    [[row.get(k, 0) for row in r["details"][split][name]] for r in reports], float
                )
                check(values.shape == (len(reports), len(indices)), "incomplete paired evaluation")
                arms[name] = values
            result[k] = dict(
                mean_per_shape={name: float(a.mean()) for name, a in arms.items()},
                connected_minus={
                    name: interval(arms["connected"] - a)
                    for name, a in arms.items()
                    if name != "connected"
                },
            )
        out[split] = result
    return dict(private=True, seeds=len(reports), results=out)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    check(not a.output.exists(), "use a fresh report")
    save(a.output, compare([json.loads(path.read_text()) for path in a.reports]))
