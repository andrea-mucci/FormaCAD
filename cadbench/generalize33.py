"""Compare frozen project scores with equal weight per credited creator."""

import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from . import benchmark33, grid28, organic16
from .benchmark28 import digest
from .generate28 import read
from .organic16_mesh import check


def compare(rows, creators):
    projects = benchmark33.summarize(rows)
    check(set(creators) == {r["project"] for r in rows}, "incomplete or mismatched evaluation")
    groups = defaultdict(list)
    for row in rows:
        creator = creators[row["project"]]
        check(isinstance(creator, str) and creator.strip(), "missing creator")
        groups[creator].append([(row[k] or {}).get("iou", 0.0) for k in benchmark33.ARMS])
    scores = np.asarray([np.mean(groups[k], axis=0) for k in sorted(groups)])
    check(np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all(), "invalid IoU")
    result = dict(
        creators=len(groups),
        projects=projects["projects"],
        largest_group=max(map(len, groups.values())),
    )
    for j, key in enumerate(benchmark33.ARMS):
        delta = scores[:, j] - scores[:, 0]
        # Resample whole creators with paired predictions. Do not interpret this
        # convenience sample as representative of a manufacturing population.
        interval = None
        if len(groups) > 1:
            rng = np.random.default_rng(33)
            means = np.concatenate(
                [rng.choice(delta, (100, len(delta))).mean(1) for _ in range(100)]
            )
            interval = np.quantile(means, [0.025, 0.975]).tolist()
        result[key] = dict(
            mean_all=float(scores[:, j].mean()),
            delta=float(delta.mean()),
            improved=int((delta > 1e-6).sum()),
            worse=int((delta < -1e-6).sum()),
            paired_creator_interval=interval,
        )
    return result


def run(root, results, output):
    check(
        read(results / "manifest.json")["index"] == digest(root / "bounded/index.jsonl"),
        "wrong release",
    )
    creators = {r["project_id"]: r["creator_id"] for r, _ in grid28.cohort(root)}
    report = compare(read(results / "rows.json"), creators)
    check(not output.exists(), "choose a fresh output")
    organic16.write(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "results", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
