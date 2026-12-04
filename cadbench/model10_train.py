"""Refit the cross-feature transformer at a larger width and depth."""

import argparse
from pathlib import Path

from . import model9_train

ARCHITECTURE = dict(width=96, layers=2)


def train(path, extra=(), epochs=8):
    model9_train.train(path, extra=extra, epochs=epochs, architecture=ARCHITECTURE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args().output)
