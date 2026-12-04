"""Measure the same constrained search with learned decoder scores removed."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import torch
from . import bench2 as b, gen2


def run(jobs):
    torch.set_num_threads(1)
    model = gen2.load(strict=True, decoder_weight=0)
    batches = defaultdict(list)
    rows = [r for r in b.trials() if r["suite"] == "operations"]
    rows_hash = b.fingerprint(rows)
    for r in rows:
        r["predictions"] = {"prior": b.predict(model, r["prompt"])}
        batches[r["layout"]].append(r)
    with ProcessPoolExecutor(jobs, initializer=b.worker) as pool:
        pairs = list(pool.map(b.group_score, batches.values()))
    scored = [r for pair in pairs for r in pair]

    def count(rows):
        return {
            "n": len(rows),
            "pass": sum(r["scores"]["prior"]["all_states"] for r in rows),
            "nominal": sum(r["scores"]["prior"]["nominal"] for r in rows),
            "rejected": sum("request" not in r["predictions"]["prior"] for r in rows),
        }

    return dict(
        weights={f: b.digest(b.ROOT / "weights" / f) for f in b.FILES},
        trials_sha256=rows_hash,
        overall=count(scored),
        groups={g: count([r for r in scored if r["group"] == g]) for g in ("compact", "prose")},
        complete_pairs=sum(all(r["scores"]["prior"]["all_states"] for r in pair) for pair in pairs),
        records=scored,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    result = run(args.jobs)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["overall"], result["groups"], result["complete_pairs"])
