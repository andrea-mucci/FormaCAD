"""Replay all annotations and independently rebuild every nominal training solid."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys

from . import corpus9, model11_audit, model12, model12_data as data
from .hybrid_native import require


def check_labels(row):
    require(
        model12.validate_labels(row) == row["spans"],
        "Training evidence does not match original spans",
    )


def check(row):
    check_labels(row)
    return corpus9.solid((row["request"], None))


def run(jobs=1):
    rows = list(data.public_rows())
    failures = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, err in enumerate(pool.map(check, rows, chunksize=8)):
            if err:
                failures.append(dict(index=i, reason=err))
            if (i + 1) % 256 == 0:
                print(i + 1, file=sys.stderr, flush=True)
    return dict(
        training_sha256=model11_audit.digest(rows),
        n=len(rows),
        passed=len(rows) - len(failures),
        failures=failures,
        lengths=Counter(len(r["request"]["features"]) for r in rows),
        linked=sum(bool(r["request"].get("relations")) for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, sort_keys=True))
