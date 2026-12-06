"""Matched raw and normalized readers trained from scratch."""

import argparse
from pathlib import Path

import torch
from . import diverse12, model9, model9_train, model12, model13
from .hybrid_native import require


def training():
    yield from diverse12.training()


def train(path, extra=(), *, device="cpu", raw=False, seed=1202, epochs=6):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    scanner = model12.scan if raw else model13.scan
    rows = [model9.encode_row(row, scanner=scanner) for row in training()]
    count = len(rows)
    reader = model12 if raw else model13
    for row in extra:
        require(
            reader.validate_labels(row) == row["spans"], "Extra annotations must replay exactly."
        )
        rows.append(model9.encode_row(row, scanner=scanner))
    print("encoded", len(rows), flush=True)
    model9_train.fit(
        path,
        rows,
        count,
        epochs,
        dict(width=96, layers=2, max_features=8),
        lr=0.00085,
        device=device,
        batch_size=32,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    train(a.output, device=a.device, raw=a.raw)
