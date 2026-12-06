"""Area-sampled distances between physical source and predicted voxel surfaces."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import intake39, organic16 as o, organic37_capture, segment35 as s
from .organic16_mesh import check, inspect


def source(tri, weights, n, seed):
    rng = np.random.default_rng(seed)
    a, b, c = tri[rng.choice(len(tri), n, p=weights)].transpose(1, 0, 2)
    u, v = rng.random((2, n, 1))
    t = np.sqrt(u)
    return (1 - t) * a + t * ((1 - v) * b + v * c)


def surface(mask, center, span, n, seed):
    """Sample exposed faces in proportion to physical area, including box faces."""
    check(
        mask.ndim == 3 and mask.dtype == bool and mask.any(), "expected nonempty voxel prediction"
    )
    rng = np.random.default_rng(seed)
    pitch = np.asarray(span)[[2, 0, 1]] / mask.shape
    padded = np.pad(mask, 1)
    faces = []
    weights = []
    for axis in range(3):
        for sign in (-1, 1):
            adjacent = np.roll(padded, -sign, axis)[1:-1, 1:-1, 1:-1]
            cells = np.argwhere(mask & ~adjacent) + 0.5
            cells[:, axis] += sign * 0.5
            faces.append(np.column_stack((cells, np.full(len(cells), axis))))
            weights.append(np.full(len(cells), np.prod(np.delete(pitch, axis))))
    w = np.concatenate(weights)
    selected = np.concatenate(faces)[rng.choice(len(w), n, p=w / w.sum())]
    delta = rng.random((n, 3)) - 0.5
    delta[np.arange(n), selected[:, 3].astype(int)] = 0
    return ((selected[:, :3] + delta) * pitch)[:, [1, 2, 0]] + center - 0.5 * span


def distance(a, b, diagonal):
    ab = cKDTree(a).query(b)[0] / diagonal
    ba = cKDTree(b).query(a)[0] / diagonal
    return dict(
        mean=float((ab.mean() + ba.mean()) / 2), p95=float(np.percentile(np.r_[ab, ba], 95))
    )


METHODS = ("coarse", "linear", "adaptive", "guarded", "blind", "projected")


def run(evaluation, fields, output, condition, count, method=None):
    methods = METHODS[:3] if method is None else method
    check(
        methods and len(set(methods)) == len(methods) and set(methods) <= set(METHODS),
        "invalid or duplicate methods",
    )
    check(
        not output.exists() and 256 <= count <= 262144,
        "choose fresh output and bounded sample count",
    )
    records = []
    for root in evaluation:
        for row, key in intake39.cohort(root, train=False):
            tri = s.learn18_data.triangles(root, row)
            meta, _, weights = inspect(tri)
            check(meta["normalized_sha256"] == key, "changed source")
            target = source(tri, weights, count, 3911)
            result = {}
            frame = None
            for name in methods:
                field, center, span, _ = organic37_capture.archive(
                    fields / key / condition / (name + ".npz")
                )
                if frame is None:
                    frame = np.stack([center, span])
                check(np.array_equal(frame, [center, span]), "different registration")
                pred = surface(field >= 0.5, center, span, count, 3912)
                result[name] = distance(target, pred, np.linalg.norm(span))
            result["resampled_source"] = distance(
                target, source(tri, weights, count, 3913), np.linalg.norm(span)
            )
            records.append(dict(key=key, results=result))
    check(records, "empty evaluation")
    aggregate = {
        name: {k: float(np.mean([r["results"][name][k] for r in records])) for k in ("mean", "p95")}
        for name in records[0]["results"]
    }
    o.write(
        output,
        dict(private=True, count=count, condition=condition, records=records, summary=aggregate),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, action="append", required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", default="full")
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--count", type=int, default=32768)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
