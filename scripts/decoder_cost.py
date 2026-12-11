"""Matched synchronous CPU timings and paired legality checks on development only."""

import argparse
import os
from pathlib import Path
import time
import numpy as np
import torch
from scripts import robust_study as study


def compare(root, label):
    folder = root / "scores" / label
    seal = study.common.read_unique(root / "dev.json")
    study.require(
        set(seal) == {study.detail_panel.key("dev", i) for i in range(1000)},
        "wrong development split",
    )
    study.initialize(root / "models" / (label + ".pt"), False)
    model = study.check_detail.model
    rounds = model.rounds
    timings = {str(n + 1): [] for n in ([3, 4, 5] if rounds == 3 else [rounds])}
    counts = dict(changed=0, gained=0, lost=0, before=0, after=0)
    for i, (key, sha) in enumerate(sorted(seal.items())):
        row = study.common.read_unique(folder / "screen" / (key + ".json"))
        draft = study.common.read_unique(folder / (key + ".draft"))
        study.require(row["sha"] == draft["sha"] == sha, "wrong scan")
        if i < 105:
            study.common.cool()
            _, obs, _ = study.detail_panel.read(root, key, sha)
            for n, times in timings.items():
                model.rounds = int(n) - 1
                start = time.perf_counter()
                # Single-threaded CPU inference is synchronous. No file I/O or kernel build.
                study.prior.infer(obs)
                if i >= 5:
                    times.append(1000 * (time.perf_counter() - start))
        before = draft.get("passes", [None] * (rounds + 1))[rounds]
        after = row["raw"].get("executable", 0)
        if before != row["decoded"]:
            study.common.cool()
            counts["changed"] += 1
            old = study.screen(row["truth"], before).get("executable", 0)
        else:
            old = after
        counts["before"] += old
        counts["after"] += after
        counts["gained"] += int(after > old)
        counts["lost"] += int(old > after)
    result = dict(
        n=len(seal),
        clamps=counts,
        torch=str(torch.__version__),
        ms_median_p90={n: np.percentile(t, [50, 90]).tolist() for n, t in timings.items()},
    )
    study.common.freeze(folder / "cost.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    args = parser.parse_args()
    os.umask(0o077)
    print(compare(args.root, args.label))
