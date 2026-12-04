"""Reconstruct training labels, check nominal solids and count cross-feature assignments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

from . import human9_intake, model9 as m, model9_train, search4


def encoded(row):
    human9_intake.check_spans(row)
    _, labels = m.encode_row(row)
    owners = []
    current = -1
    for tag, owner, _, _ in labels:
        if m.TAGS[tag].startswith("op:"):
            current += 1
            owners.append(current)
        elif owner >= 0:
            owners.append(owner)
    return owners != sorted(owners)


def solid(pair):
    request, cache = pair
    digest = hashlib.sha256(
        json.dumps(request, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if cache and (cache / digest).is_file():
        return None
    try:
        search4.solid(request)
    except Exception as exc:
        return str(exc)
    if cache:
        (cache / digest).touch()
    return None


def run(jobs, cache=None):
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    rows = list(model9_train.public_rows())
    digest = hashlib.sha256()
    failures = []
    noncontiguous = linked = 0
    with ProcessPoolExecutor(jobs) as pool:
        results = pool.map(solid, ((r["request"], cache) for r in rows), chunksize=8)
        for i, (row, error) in enumerate(zip(rows, results, strict=True)):
            digest.update((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
            noncontiguous += encoded(row)
            linked += bool(row["request"].get("relations"))
            if error:
                failures.append(dict(index=i, reason=error))
            if (i + 1) % 400 == 0:
                print(i + 1, file=sys.stderr, flush=True)
    return dict(
        training_sha256=digest.hexdigest(),
        n=len(rows),
        noncontiguous=noncontiguous,
        linked=linked,
        passed=len(rows) - len(failures),
        failures=failures,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--cache",
        type=Path,
        help="Optional trusted local directory of successful graph hashes for this kernel version",
    )
    a = p.parse_args()
    print(json.dumps(run(a.jobs, a.cache), indent=2, sort_keys=True))
