"""Seeded dimensional fixtures. IDs and ordering are part of the benchmark contract."""

import json
import random
from pathlib import Path

KINDS = ("plate", "washer", "block", "tube", "tray")


def generate(count=1000, seed=17):
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    for i in range(count):
        kind = KINDS[i % len(KINDS)]
        w, d, t, m, h = (
            rng.randint(40, 160),
            rng.randint(35, 105),
            rng.randint(8, 38),
            rng.randint(4, 7),
            rng.randint(2, 6),
        )
        if kind == "plate" and i < 15:
            w, d, t, m, h = (60, 80, 90)[i // 5], 40, 5, 5, 4
        elif kind in ("washer", "tube"):
            w = rng.randint(14, 90)
            d, h, t = (
                w,
                w - 2 * rng.randint(2, 6),
                (round(rng.uniform(1, 5), 3) if kind == "washer" else rng.randint(20, 125)),
            )
        elif kind == "tray":
            t = max(t, 2 * m)
        yield dict(id=f"{kind}-{i:06d}", kind=kind, w=w, d=d, t=t, m=m, h=h)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_rows(path, rows):
    with Path(path).open("w") as stream:
        for row in rows:
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    write_rows(a.path, generate(a.count, a.seed))
