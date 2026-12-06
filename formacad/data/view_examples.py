"""Paired registered captures for learning when to request an underside view."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

import formacad.data.intent_examples as intent_examples_module
import formacad.models.channel_edits as channel_edits_module
import formacad.data.fluted as fluted_module
from formacad.data.mesh_io import check, depth_views


def underside(tri):
    reflected = tri * [1, 1, -1]
    lo, hi = reflected.min((0, 1)), reflected.max((0, 1))
    depth, mask, _ = depth_views(reflected, dict(center_mm=(lo + hi) / 2, extent_mm=hi - lo))
    return depth[2], mask[2]


def augment(x, depth, mask):
    """Encode bottom rim evidence in unused columns of the axial summary token."""
    depth, mask = np.asarray(depth), np.asarray(mask)
    check(
        depth.shape == mask.shape == (64, 64)
        and mask.dtype == bool
        and mask.any()
        and np.isfinite(depth).all(),
        "invalid underside",
    )
    peak = depth[mask].max()
    rim = mask & (depth >= peak - 0.01)
    check(rim.sum() >= 16, "insufficient bottom rim")
    holes = sorted(channel_edits_module.regions(rim), key=np.sum, reverse=True)
    y = x.copy()
    y[1, 8:12] = [1, min(len(holes), 4) / 3, rim.mean(), mask.mean()]
    for i, h in enumerate(holes[:3]):
        y[1, 12 + 2 * i : 14 + 2 * i] = [min(1, h.sum() / 32), mask[h].mean()]
    y[1, 18:82] = rim.reshape(8, 8, 8, 8).mean((1, 3)).ravel()
    return y


def registered(x, arrays, depth, mask):
    y = augment(x, depth, mask)
    check(np.array_equal(mask, arrays["mask"][2]), "underside silhouette mismatch")
    top = arrays["depth_mm"][2][mask]
    bottom = depth[mask]
    check(
        max(abs(top).max(), abs(bottom).max()) <= 31 * float(arrays["pitch_mm"]) + 0.02
        and abs(top.max() - bottom.max()) <= 0.02
        and (top + bottom >= -0.02).all(),
        "inconsistent registered depths",
    )
    return y


def counts(x):
    check(x[1, 8] == 1, "missing underside")
    return round(float(3 * x[1, 1])), round(float(3 * x[1, 9]))


def pair(i):
    r = fluted_module.design(i)
    meta, arrays = fluted_module.sample(r)
    x = intent_examples_module.observe(
        intent_examples_module.degraded(arrays, np.random.default_rng([38, i])), partial=True
    )
    return (
        x,
        registered(x, arrays, *underside(arrays["triangles_mm"])),
        r,
        meta["normalized_sha256"],
    )


def ids(split):
    start, count = dict(train=(5100000, 1536), cal=(5200000, 128), test=(5300000, 192))[split]
    return range(start, start + count)


def build(previous, output, workers):
    seen = set()
    for split in ("train", "cal", "test"):
        with np.load(previous / f"{split}.npz", allow_pickle=False) as z:
            seen.update(z["hashes"].tolist())
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for split in ("train", "cal", "test"):
            rows = []
            for row in pool.map(pair, ids(split), chunksize=4):
                check(row[-1] not in seen, "duplicate normalized shape")
                seen.add(row[-1])
                rows.append(row)
                if len(rows) % 128 == 0:
                    print(split, len(rows), flush=True)
            x, y, r, h = zip(*rows, strict=True)
            np.savez_compressed(
                output / f"{split}.npz", initial=x, extra=y, recipes=json.dumps(r), hashes=h
            )


def read(root):
    splits = {}
    seen = set()
    for split in ("train", "cal", "test"):
        with np.load(root / f"{split}.npz", allow_pickle=False) as z:
            r = json.loads(z["recipes"].item())
            h = z["hashes"].tolist()
            check(r == [fluted_module.design(i) for i in ids(split)], "unexpected split")
            check(len(set(h)) == len(h) == len(r) and seen.isdisjoint(h), "duplicate shape")
            seen.update(h)
            x, y = z["initial"], z["extra"]
            check(
                x.shape == y.shape == (len(r), 11, 130)
                and np.isfinite(x).all()
                and np.isfinite(y).all(),
                "invalid features",
            )
            stripped = y.copy()
            stripped[:, 1, 8:82] = 0
            check(np.array_equal(stripped, x) and (y[:, 1, 8] == 1).all(), "unpaired observations")
            splits[split] = {
                k: list(zip(a, r, strict=True)) for k, a in (("initial", x), ("extra", y))
            }
    return splits


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    build(**vars(p.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "data": "intent_examples_module",
        "multi29": "channel_edits_module",
        "organic28": "fluted_module",
    },
)
