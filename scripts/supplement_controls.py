"""Retain every failed control and add fresh cases until 500 have fully evaluated."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from formacad.kernel.axial_program import require
from scripts import local_controls as controls


def supplement(root, task, *, verify=False):
    original = controls.verified(root, task)
    directory = root / "local-controls" / task
    rows = controls.read_rows(directory, task)
    needed = sum(bool(row and (row.get("failed") or row.get("failed_rims"))) for row in rows)
    out = directory / "supplement"

    def bind(name, value):
        path = out / name
        if verify:
            require(controls.small(path) == value, "changed supplemental control")
        else:
            controls.common.freeze(path, value)

    if not needed and not out.exists() and verify:
        return combine(task, original, {}, [])
    if not verify:
        controls.seal(out, task)
    bind("source.json", controls.source(task))
    bind("parent.json", original)
    extra = []
    counts = Counter()
    for i in range(controls.START[task] + 50000, controls.START[task] + 60000):
        if not needed:
            break
        counts["screened"] += 1
        row = controls.small(out / f"{i}.json") if verify else controls.worker((out, task, i))
        extra.append(row)
        if row is None:
            continue
        counts.update(row)
        counts["attempts"] += 1
        needed -= int(not row.get("failed") and not row.get("failed_rims"))
    require(not needed, "incomplete supplement")
    result = dict(counts)
    bind("summary.json", result)
    return combine(task, original, result, extra)


def combine(task, original, supplement, extra):
    """The original enable flag is superseded. B4 uses the strict restore ratio alone."""
    counts = Counter(
        {k: v for k, v in original.items() if type(v) is int and k not in ("n", "last")}
    )
    counts.update({k: v for k, v in supplement.items() if k not in ("attempts", "screened")})
    result = dict(
        counts,
        n=original["n"] + supplement.get("attempts", 0),
        fully_evaluated=500,
        base=original,
        supplement=supplement,
        supplement_binding=hashlib.sha256(
            json.dumps(extra, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
    )
    if task == "add":
        result.update(
            enable=counts["restored"] > 5 * counts["spurious"], base_enable_superseded=True
        )
    return result


def verified(root, task):
    return supplement(root, task, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("task", choices=controls.START)
    args = parser.parse_args()
    os.umask(0o077)
    require(
        not any((p / ".git").exists() for p in (args.root.resolve(), *args.root.resolve().parents)),
        "private output only",
    )
    print(json.dumps(supplement(args.root, args.task), sort_keys=True))
