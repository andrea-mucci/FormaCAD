"""Pair wider runs with the original width study by parent, seed, split and design."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .organic16_mesh import check
from .shared39_compare import interval


def compare(reference, wide, name):
    check(len(reference) == len(wide) >= 2, "need at least two paired runs")
    seeds = {r["seed"] for r in reference}
    other = {r["seed"]: r for r in wide}
    check(len(seeds) == len(reference) and seeds == set(other), "duplicate or mismatched seeds")
    for a in reference:
        b = other[a["seed"]]
        check(
            a["private"] is b["private"] is True
            and a["weights"]["parent"] == b["weights"]["parent"]
            and name in b["weights"]
            and all(a[k] == b[k] == reference[0][k] for k in ("sources", "steps", "identities")),
            "mismatched provenance or designs",
        )
    result = {}
    for split, ids in reference[0]["identities"].items():
        check(ids and len(ids) == len(set(ids)), "invalid designs")
        metrics = result[split] = {}
        for key in (
            "channel_state_accuracy",
            "iou48",
            "radius_mae_mm",
            "height_mae_mm",
            "wrong",
            "guarded_wrong",
            "guarded_correct",
            "guarded_missed_edit",
        ):
            values = {}
            for arm in ("parent", "compact", "large", name):
                runs = [other[a["seed"]] if arm == name else a for a in reference]
                x = np.asarray(
                    [
                        [
                            row.get(key, 0)
                            if key.startswith("guarded_") or key == "wrong"
                            else row[key]
                            for row in r["details"][split][arm]
                        ]
                        for r in runs
                    ],
                    float,
                )
                check(
                    x.shape == (len(reference), len(ids)) and np.isfinite(x).all(), "missing scores"
                )
                values[arm] = x
            metrics[key] = dict(
                means={k: float(v.mean()) for k, v in values.items()},
                wider_minus={
                    k: interval(values[name] - values[k]) for k in ("parent", "compact", "large")
                },
            )
    return dict(private=True, seeds=sorted(seeds), wider=name, results=result)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "wide"):
        p.add_argument("--" + key, nargs="+", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = compare(
        *[
            [json.loads(path.read_text()) for path in group]
            for group in (args.reference, args.wide)
        ],
        args.name,
    )
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
