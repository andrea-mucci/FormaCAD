"""Build a private paired clean and degraded observation corpus for Gen-37."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

import formacad.models.channel_encoder as channel_encoder_module
import formacad.data.fluted as fluted_module
from formacad.data.mesh_io import check


def signature(points, normals):
    """Summarize the outside wall in horizontal bands in the aligned observation frame."""
    p, n = np.asarray(points, float), np.asarray(normals, float)
    check(
        p.ndim == 2
        and p.shape == n.shape
        and p.shape[1] == 3
        and len(p)
        and np.isfinite(p).all()
        and np.isfinite(n).all(),
        "invalid point samples",
    )
    height = np.ptp(p[:, 2])
    check(height > 0, "flat point samples")
    z = (p[:, 2] - p[:, 2].min()) / height
    rows = np.zeros((6, 20), np.float32)
    for i, row in enumerate(rows):
        keep = (z >= i / 6) & (z < (i + 1) / 6) & (abs(n[:, 2]) < 0.97)
        xy, normal = p[keep, :2], n[keep, :2]
        if len(xy) < 24:
            continue
        lo, hi = np.percentile(xy, (2, 98), axis=0)
        center, span = (lo + hi) / 2, (hi - lo) / 2
        if span.min() < 1e-5:
            continue
        d = (xy - center) / span
        radius = np.linalg.norm(d, axis=1)
        outside = (radius > 0.74) & ((d * normal).sum(1) > 0)
        if outside.sum() < 24:
            continue
        theta = np.arctan2(d[outside, 1], d[outside, 0])
        # Jointly fit eccentricity, centering and higher harmonics on irregular samples.
        harmonics = theta[:, None] * np.arange(1, 9)
        a = np.column_stack((np.ones(len(theta)), np.cos(harmonics), np.sin(harmonics)))
        coef = np.linalg.solve(a.T @ a + 0.1 * np.eye(17), a.T @ radius[outside])
        row[:] = [
            1,
            height / 100,
            center[0] / 25,
            *list(span / 40),
            coef[0],
            coef[1],
            coef[2],
            *list(6 * coef[3:9]),
            *list(6 * coef[11:17]),
        ]
    return rows.ravel()


def observe(arrays, partial=False):
    if partial:
        # Use the axial planes as temporary padding so no mesh or oblique camera is required.
        x = channel_encoder_module.features(
            arrays, (arrays["depth_mm"], arrays["mask"], arrays["pitch_mm"])
        )
    else:
        x = channel_encoder_module.observe(arrays)[0].numpy()
    x[0, 8:128] = signature(arrays["points_mm"], arrays["normals"])
    if partial:
        x[8:] = 0
    return x


def degraded(arrays, rng):
    """Subsample oriented points, jitter coordinates, retain exact normals and axial views."""
    idx = rng.choice(len(arrays["points_mm"]), size=len(arrays["points_mm"]) // 4, replace=False)
    return dict(
        arrays,
        points_mm=arrays["points_mm"][idx] + rng.normal(0, 0.10, (len(idx), 3)),
        normals=arrays["normals"][idx],
    )


def item(i):
    recipe = fluted_module.design(i)
    meta, arrays = fluted_module.sample(recipe)
    clean = observe(arrays)
    noisy = observe(degraded(arrays, np.random.default_rng([37, i])), partial=True)
    return clean, noisy, recipe, meta["normalized_sha256"]


def indices(extra=1024, test=96):
    check(0 < extra < 100000 and 0 < test < 100000, "invalid split counts")
    return dict(
        train=[*range(2048), *range(3800000, 3800256), *range(4100000, 4100000 + extra)],
        cal=range(3100000, 3100064),
        test=range(4200000, 4200000 + test),
    )


def build(output, workers, extra, test):
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    with ProcessPoolExecutor(workers) as pool:
        for split, ids in indices(extra, test).items():
            records = []
            for record in pool.map(item, ids, chunksize=8):
                check(record[-1] not in seen, "repeated normalized mesh")
                seen.add(record[-1])
                records.append(record)
                if len(records) % 256 == 0:
                    print(split, len(records), flush=True)
            x, y, r, h = zip(*records)
            np.savez_compressed(
                output / f"{split}.npz",
                clean=x,
                partial=y,
                recipes=json.dumps(r),
                hashes=h,
                indices=list(ids),
            )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--extra", type=int, default=1024)
    parser.add_argument("--test", type=int, default=96)
    args = parser.parse_args()
    build(args.output, args.workers, args.extra, args.test)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"j": "channel_encoder_module", "organic28": "fluted_module"}
)
