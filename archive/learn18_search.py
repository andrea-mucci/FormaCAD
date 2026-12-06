"""Search previously reviewed local Gen-16 arrays with a private cross-modal model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .learn18 import encode, load


def rank(model, query, gallery, direction):
    if direction not in ("points_to_views", "views_to_points") or not gallery:
        raise ValueError("Supply a search direction and a nonempty gallery")

    def vectors(path):
        with np.load(path, allow_pickle=False) as arrays:
            return encode(model, arrays)

    i = int(direction == "views_to_points")
    target = vectors(query)[i]
    rows = [
        dict(
            file=str(path), distance=float(torch.linalg.vector_norm(target - vectors(path)[1 - i]))
        )
        for path in gallery
    ]
    return sorted(rows, key=lambda r: r["distance"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--direction", choices=("points_to_views", "views_to_points"), default="points_to_views"
    )
    args = parser.parse_args()
    print(json.dumps(rank(load(args.weights), args.query, args.gallery, args.direction), indent=2))


if __name__ == "__main__":
    main()
