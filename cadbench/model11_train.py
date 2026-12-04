"""Compare transformer sizes on identical longer requests."""

import argparse
from pathlib import Path
import torch
from . import model9, model9_train, model11_data as data

SIZES = {"small": dict(width=64, layers=1), "large": dict(width=168, layers=3)}


def train(path, size, epochs=6, threads=4):
    torch.set_num_threads(threads)
    torch.manual_seed(1102)
    rows = [model9.encode_row(row, scanner=data.scan) for row in data.public_rows()]
    model9_train.fit(
        path, rows, len(rows), epochs, dict(**SIZES[size], max_features=data.MAX), lr=0.0018
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=SIZES, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    train(a.output, a.size, threads=a.threads)
