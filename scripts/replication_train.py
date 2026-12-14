"""Fixed from-scratch T1 replication schedule for an authorized temporary RunPod."""

import argparse
import os
from pathlib import Path

from formacad.kernel.axial_program import require
from scripts import train_detail


def schedule(cache, output, seed, workers):
    require(bool(os.getenv("RUNPOD_POD_ID")), "Gen-63 training requires RunPod")
    require(seed in (6101, 6102) and workers > 0, "invalid replication schedule")
    return argparse.Namespace(
        source=cache,
        output=output,
        cache=cache,
        seed=seed,
        workers=workers,
        derive_binding=True,
        gen59=True,
        defects=True,
        arm="T1",
        count=192000,
        presentations=2400000,
        microbatch=64,
        timing=False,
        prefix=None,
        continuation=None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=(6101, 6102))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    train_detail.train(schedule(args.cache, args.output, args.seed, args.workers))
