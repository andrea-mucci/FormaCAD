"""Challenge the optional supplied height check with correct and shared faulty scales."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import private_io
from formacad.eval import mixed_review
from formacad.inspect import source_checks, reconstruct


def trial(group, i):
    target, obs, request = mixed_review.example(group, i, 54070000)
    truth = target["height"]
    error = np.random.default_rng([5407, i, mixed_review.GROUPS.index(group)]).uniform(-0.05, 0.05)
    result = {}
    for condition, scale in (("aligned", 1.0), ("wrong_scale", 1.04)):
        shifted = {
            key: (value if key.endswith("mask") else value * scale) for key, value in obs.items()
        }
        try:
            predicted = reconstruct.preview(shifted, request)["source"]["height"]
        except ValueError:
            predicted = None
        for mode, reading in (
            ("none", None),
            ("independent", truth + error),
            ("shared", truth * scale + error),
        ):
            returned = predicted is not None
            if returned and reading is not None:
                try:
                    source_checks.discrepancy(predicted, reading, 0.05, 0.5)
                except ValueError:
                    returned = False
            result[condition + "_" + mode] = dict(
                returned=returned, wrong=returned and abs(predicted - truth) > 0.5
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    rows = [trial(group, i) for group in mixed_review.GROUPS[:3] for i in range(32)]
    result = {
        key: {metric: sum(r[key][metric] for r in rows) for metric in ("returned", "wrong")}
        for key in rows[0]
    }
    result["attempted_per_condition"] = len(rows)
    if not args.verify:
        private_io.private_output(args.output)
    private_io.study_results(args.output, rows, result, verify=args.verify)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
