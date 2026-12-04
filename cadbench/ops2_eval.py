"""Compare scoring rules under identical grammar constraints on development designs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from . import ops2


def evaluate(n):
    torch.set_num_threads(1)
    counts = Counter()
    cases = []
    for family, row in ops2.sources("validation"):
        if counts[family] < n:
            cases.append((family, row))
            counts[family] += 1
    report = dict(
        split="validation",
        selection=f"first {n} per source",
        cases_sha256=hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        checkpoint_sha256=ops2.digest(ops2.WEIGHTS),
        beam=16,
        results={},
    )
    for mode, options in (
        ("combined", {}),
        ("local_scores", dict(decoder_weight=0)),
        ("decoder_scores", dict(prior_weight=0)),
    ):
        model = ops2.load(**options)
        scores = {k: Counter(total=0, exact=0, replayed=0, rejected=0) for k in counts}
        for family, row in cases:
            s = scores[family]
            s["total"] += 1
            try:
                a = model.inspect(row["prompt"], limit=report["beam"])
            except ValueError:
                s["rejected"] += 1
                continue
            replay = ops2.execute(a["program"], a["program_inputs"])
            if replay["request"] != a["request"]:
                raise AssertionError("Replay mismatch")
            s["replayed"] += 1
            s["exact"] += int(
                a["request"] == dict(row["request"], edits=[])
                and [b["parameter"] for b in a["bindings"]] == row["bindings"]
            )
        scores["all"] = {k: sum(s[k] for s in scores.values()) for k in next(iter(scores.values()))}
        print(mode, scores["all"], flush=True)
        report["results"][mode] = scores
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, nargs="?", default=ops2.OUT / "operations.json")
    p.add_argument("--per-source", type=int, default=40)
    args = p.parse_args()
    if args.per_source < 1:
        p.error("--per-source must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evaluate(args.per_source), indent=2) + "\n")
