"""Check every training annotation and reconstruct every nominal solid."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

from . import corpus9, model9, model11_data as data
from .hybrid_native import require


def digest(rows):
    return hashlib.sha256(
        "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode()
    ).hexdigest()


def check_labels(row):
    _, labels = model9.encode_row(row, scanner=data.scan)
    result = model9._compile(row["text"], data.scan(row["text"]), labels, max_features=data.MAX)
    require(
        result["request"] == row["request"] and result["trace"]["evidence"] == row["spans"],
        "Training annotation differs from replay",
    )


def run(jobs, cache=None):
    rows = list(data.public_rows())
    for row in rows:
        check_labels(row)
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    failures = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, err in enumerate(
            pool.map(corpus9.solid, ((r["request"], cache) for r in rows), chunksize=4)
        ):
            if err:
                failures.append(dict(index=i, reason=err))
            if (i + 1) % 200 == 0:
                print(i + 1, file=sys.stderr, flush=True)
    return dict(
        training_sha256=digest(rows),
        n=len(rows),
        passed=len(rows) - len(failures),
        failures=failures,
        lengths=Counter(len(r["request"]["features"]) for r in rows),
        linked=sum(bool(r["request"].get("relations")) for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--cache", type=Path, help="Trusted local nominal graph hashes for the same kernel"
    )
    a = p.parse_args()
    print(json.dumps(run(a.jobs, a.cache), indent=2, sort_keys=True))
