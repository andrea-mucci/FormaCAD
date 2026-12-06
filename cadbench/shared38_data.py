"""Register fluted edits and occupancy supervision in the same observation frame."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

from . import fusion38_data as f, view38_data as v
from .organic16_mesh import check


def encode(arrays):
    p, n, cams, center, span = f.observations23.frame(arrays)
    field = f.inputs(*f.encode(p, n, cams), f.KEEP[0])
    return field, v.data.observe(arrays, partial=True), center, span


def case(job):
    folder, i = job
    recipe = v.organic28.design(i)
    meta, a = v.organic28.sample(recipe)
    tri = a.pop("triangles_mm")
    x, t, c, s = encode(v.data.degraded(a, np.random.default_rng([38, i])))
    y = f.generate26.raster(tri, c, s, 32)
    key = meta["normalized_sha256"]
    path = folder / (key + ".npz")
    with path.open("xb") as stream:
        np.savez(stream, x=x, t=t, truth=y)
    return dict(
        key=key,
        grid=f.o.digest(np.packbits(y).tobytes()),
        sha256=f.o.digest(path.read_bytes()),
        index=i,
    )


def build(output, workers):
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    with ProcessPoolExecutor(workers) as pool:
        for split, count in (("train", 384), ("test", 192)):
            rows = []
            for row in pool.map(case, ((output, i) for i in v.ids(split)[:count])):
                rows.append(row)
                if len(rows) % 32 == 0:
                    print(split, len(rows), flush=True)
            groups[split] = rows
    for k in ("key", "grid"):
        values = [r[k] for rows in groups.values() for r in rows]
        check(len(set(values)) == len(values), "duplicate shape")
    f.o.write(output / "manifest.json", groups)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    build(**vars(p.parse_args()))
