"""Audit every public training annotation and build its nominal solid."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys

from . import human8_intake, model8_train, search4


def check(row):
    try:
        human8_intake.check_spans(row)
    except ValueError as exc:
        return dict(stage="annotation", reason=str(exc))
    try:
        search4.solid(row["request"])
    except Exception as exc:
        return dict(stage="nominal solid", reason=str(exc))
    return None


def run(jobs):
    rows = list(model8_train.public_rows())
    digest = hashlib.sha256()
    failures = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, (row, error) in enumerate(
            zip(rows, pool.map(check, rows, chunksize=8), strict=True)
        ):
            digest.update((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
            if error:
                failures.append(dict(index=i, **error))
            if (i + 1) % 400 == 0:
                print(i + 1, file=sys.stderr, flush=True)
    return dict(
        training_sha256=digest.hexdigest(),
        n=len(rows),
        passed=len(rows) - len(failures),
        failures=failures,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, sort_keys=True))
