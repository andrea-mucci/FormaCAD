"""Register fluted edits and occupancy supervision in the same observation frame."""

import formacad.cli.field_generation as field_generation_module
import formacad.data.fluted as fluted_module
import formacad.data.intent_examples as intent_examples_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

import formacad.data.fusion_examples as fusion_examples_module
import formacad.data.view_examples as view_examples_module
from formacad.data.mesh_io import check


def encode(arrays):
    p, n, cams, center, span = observations_module.frame(arrays)
    field = fusion_examples_module.inputs(
        *fusion_examples_module.encode(p, n, cams), fusion_examples_module.KEEP[0]
    )
    return field, intent_examples_module.observe(arrays, partial=True), center, span


def case(job):
    folder, i = job
    recipe = fluted_module.design(i)
    meta, a = fluted_module.sample(recipe)
    tri = a.pop("triangles_mm")
    x, t, c, s = encode(intent_examples_module.degraded(a, np.random.default_rng([38, i])))
    y = field_generation_module.raster(tri, c, s, 32)
    key = meta["normalized_sha256"]
    path = folder / (key + ".npz")
    with path.open("xb") as stream:
        np.savez(stream, x=x, t=t, truth=y)
    return dict(
        key=key,
        grid=sources_module.digest(np.packbits(y).tobytes()),
        sha256=sources_module.digest(path.read_bytes()),
        index=i,
    )


def build(output, workers):
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    with ProcessPoolExecutor(workers) as pool:
        for split, count in (("train", 384), ("test", 192)):
            rows = []
            for row in pool.map(
                case, ((output, i) for i in view_examples_module.ids(split)[:count])
            ):
                rows.append(row)
                if len(rows) % 32 == 0:
                    print(split, len(rows), flush=True)
            groups[split] = rows
    for k in ("key", "grid"):
        values = [r[k] for rows in groups.values() for r in rows]
        check(len(set(values)) == len(values), "duplicate shape")
    sources_module.write(output / "manifest.json", groups)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    build(**vars(p.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"f": "fusion_examples_module", "v": "view_examples_module"}
)
