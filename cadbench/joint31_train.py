"""Train the wider joint editor on the unchanged Gen-30 comparison."""

import argparse
import os
from pathlib import Path

import torch

from .joint30_train import benchmark, dataset


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    args = p.parse_args()
    benchmark(dataset(args.root, 1024, 64, 64), args.output, args.seeds, 500, sizes=("wide",))
