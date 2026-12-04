"""Audit an expanded default pilot against the original data and local reference solids."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.design import compare_shapes, metrics  # noqa: E402
from cadbench.geometry import MM  # noqa: E402
from cadbench.phase1 import read_shape  # noqa: E402


def audit(root):
    data = (root / "pairs.jsonl").read_bytes()
    old = (ROOT / "results/phase1-community/synthetic-pairs.jsonl").read_bytes()
    summary = json.loads((root / "summary.json").read_text())
    if hashlib.sha256(data).hexdigest() != summary["sha256"] or not data.startswith(old):
        raise ValueError("expected unchanged first pilot and matching digest")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != summary["pairs"] or len({r["completion"] for r in rows}) != len(rows):
        raise ValueError("missing or duplicate target programs")
    candidates = []
    comparisons = 0
    for i, row in enumerate(rows):
        family = row["family"]
        if (
            row["split"] != summary["split_by_family"][family]
            or row["id"] != f"{family}-{i // 3}-{i % 3}"
            or row["training_approved"] is not False
        ):
            raise ValueError("unexpected split, ordering or approval")
        path = root / f"{i // 3}-{i % 3}.brep"
        candidates.append((path, metrics(read_shape(path))["bounds_mm"]))
    for (a, ba), (b, bb) in itertools.combinations(candidates, 2):
        if any(abs(x - y) > MM for x, y in zip(ba, bb, strict=True)):
            continue
        comparisons += 1
        check = compare_shapes(read_shape(a), read_shape(b))
        if check["status"] != "fail":
            raise ValueError(f"duplicate or inconclusive reference shapes {a} and {b}")
    return dict(
        pairs_sha256=summary["sha256"],
        unchanged_original_rows=len(old.splitlines()),
        rows_by_split=dict(Counter(r["split"] for r in rows)),
        unique_programs=len(rows),
        distinct_placed_reference_solids=len(candidates),
        pairs_with_matching_bounds=comparisons,
        scope="All nominal and edited reference solids in their original coordinates. Pairs with matching bounds use the project shape comparison. This does not detect rotated, translated, scaled or structurally related variants.",
        training_approved=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.run), indent=2, sort_keys=True))
