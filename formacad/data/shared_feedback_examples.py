"""Generate paired registered observations with and without extra depth noise."""

import formacad.cli.field_generation as field_generation_module
import formacad.data.fluted as fluted_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

import formacad.data.intent_examples as intent_examples_module
import formacad.data.paired_examples as paired_examples_module  # noqa: F401  (legacy module export)
from formacad.data.mesh_io import check

START = dict(train=10100000, test=10300000)
CONDITIONS = ("clean", "noisy")


def jitter(obs, index):
    rng = np.random.default_rng([42, index, 1])
    delta = rng.normal(0, 0.10, obs["mask"].shape) * obs["mask"]
    return dict(obs, depth_mm=obs["depth_mm"] + delta)


def sample(index):
    meta, a = fluted_module.sample(fluted_module.design(index))
    tri = a.pop("triangles_mm")
    obs = intent_examples_module.degraded(a, np.random.default_rng([42, index]))
    return meta["normalized_sha256"], tri, obs


def capture(index, noisy=False):
    obs = sample(index)[2]
    return jitter(obs, index) if noisy else obs


def case(job):
    folder, index = job
    key, tri, obs = sample(index)
    _, _, _, center, span = observations_module.frame(obs)
    truth = field_generation_module.raster(tri, center, span, 32)
    *_, noisy_span = observations_module.frame(jitter(obs, index))
    noisy_truth = field_generation_module.raster(tri, center, noisy_span, 32)
    path = folder / (key + ".npz")
    with path.open("xb") as stream:
        np.savez_compressed(stream, truth=truth, noisy_truth=noisy_truth, **obs)
    return dict(
        key=key,
        grid=sources_module.digest(np.packbits(truth).tobytes()),
        sha256=sources_module.digest(path.read_bytes()),
        index=index,
    )


def validate(groups):
    check(set(groups) == set(START), "wrong splits")
    for k, rows in groups.items():
        check(
            1 <= len(rows) <= 100000
            and all(r["index"] == START[k] + i for i, r in enumerate(rows)),
            "unexpected split",
        )
    for key in ("key", "grid"):
        values = [r[key] for rows in groups.values() for r in rows]
        check(len(set(values)) == len(values), "repeated shape")


def build(output, train, test, workers):
    check(1 <= workers <= 8 and 1 <= min(train, test) <= max(train, test) <= 100000, "bad sizes")
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    with ProcessPoolExecutor(workers) as pool:
        for k, n in dict(train=train, test=test).items():
            rows = groups[k] = []
            for r in pool.map(case, ((output, START[k] + i) for i in range(n))):
                rows.append(r)
                if len(rows) % 32 == 0:
                    print(k, len(rows), flush=True)
    validate(groups)
    sources_module.write(output / "manifest.json", groups)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    for k, n in dict(train=768, test=96, workers=3).items():
        p.add_argument("--" + k, type=int, default=n)
    build(**vars(p.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"j": "intent_examples_module", "d": "paired_examples_module"}
)
