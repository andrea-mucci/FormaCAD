"""Train paired long readers on identical prompts and schedules."""

import argparse
from pathlib import Path
import torch
from . import model9, model9_train, model12_data as data

SIZES = {"small": dict(width=96, layers=2), "large": dict(width=336, layers=4)}


def train(path, size="small", epochs=6, threads=1, extra=(), *, device="cpu", seed=1202):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rows = [model9.encode_row(row, scanner=data.scan) for row in data.public_rows()]
    count = len(rows)
    rows.extend(model9.encode_row(row, scanner=data.scan) for row in extra)
    model9_train.fit(
        path,
        rows,
        count,
        epochs,
        dict(**SIZES[size], max_features=data.MAX),
        lr=0.00085,
        device=device,
        batch_size=32,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=SIZES, required=True)
    p.add_argument("--seed", type=int, default=1202)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    train(a.output, a.size, threads=a.threads, device=a.device, seed=a.seed)
