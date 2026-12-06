"""Retrospective recovery on verified Gen-35 fixtures with and without extra probes."""

import argparse
import os
from pathlib import Path
import random

from . import corpus35, recover36 as rec, tools34, unified_geometry as geo


def evaluate(root, model):
    rows = []
    for row, trace in corpus35.verified(root, "test"):
        if not row["valid"]:
            continue
        target = row["request"]
        edits = [{}, *target["edits"]]
        result = dict(family=row["family"], sparse_review=False, matched=0, expected=len(edits))
        try:
            rec.recover(rec.observe(target, edits), model)
        except rec.Review:
            result["sparse_review"] = True
        # These extra measurements are simulated from the known source graph.
        # The original edit labels and STEP bodies are withheld during fitting.
        rng = random.Random(row["request_sha256"])
        probes = [{}] + [
            {k: v + rng.uniform(-0.2, 0.2) for k, v in sorted(target["parameters"].items())}
            for _ in range(16)
        ]
        try:
            pred, report = rec.recover(rec.observe(target, probes), model)
        except rec.Review:
            rows.append(result)
            continue
        result["repair"] = report
        folder = (root / row["trace"]).parent / trace["accepted"]
        for check in trace["attempts"][0]["inspection"]["checks"]:
            actual = geo.oracle(pred, check["edit"])
            reference = geo.read_shape(folder / check["step"])
            result["matched"] += int(geo.compare_shapes(reference, actual)["ok"])
        rows.append(result)
    return dict(
        designs=len(rows),
        sparse_review=sum(r["sparse_review"] for r in rows),
        matched=sum(r["matched"] for r in rows),
        expected=sum(r["expected"] for r in rows),
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = evaluate(args.native, rec.load(args.model))
    tools34.save(args.output, result)
    print({k: v for k, v in result.items() if k != "rows"})
    return int(not result["designs"] or result["matched"] != result["expected"])


if __name__ == "__main__":
    raise SystemExit(main())
