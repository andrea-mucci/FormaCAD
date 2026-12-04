"""Single-thread CPU latency for one normalized prompt at a time, excluding geometry."""

import argparse
import json
from random import Random
from statistics import median
from time import perf_counter_ns

import torch

from . import whole7 as w, whole7_data as data


def run(repeats):
    torch.set_num_threads(1)
    rows = [w.tokens(r["text"]) for r in data.evaluation()]
    decoders = {
        "rules": w.alignment,
        "small": lambda x, v: w.generate(x, v, w.SMALL),
        "large": w.generate,
    }
    times = {k: [] for k in decoders}
    for decode in decoders.values():
        for pair in rows[:10]:
            decode(*pair)
    rng = Random(777)
    for _ in range(repeats):
        rng.shuffle(rows)
        for pair in rows:
            order = list(decoders)
            rng.shuffle(order)
            for k in order:
                start = perf_counter_ns()
                decoders[k](*pair)
                times[k].append((perf_counter_ns() - start) / 1e6)
    return dict(
        scope="Warm CPU trace prediction only, batch size one. Excludes tokenization, guards, lowering and CAD.",
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        prompts=len(rows),
        repeats=repeats,
        timing_ms={
            k: dict(median=round(median(t), 4), p95=round(sorted(t)[(95 * len(t) - 1) // 100], 4))
            for k, t in times.items()
        },
        checkpoint_bytes={p.name: p.stat().st_size for p in (w.SMALL, w.WEIGHTS)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, choices=range(1, 21), default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.repeats), indent=2))
