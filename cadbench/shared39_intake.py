"""Replay a compatible private training release and protect previous evaluation sources."""

import argparse
import os
from pathlib import Path

from . import fusion38_prepare as prep, intake39
from .organic16_mesh import check

s = prep.s


def run(batch, dataset, latest, output):
    base = s.read(dataset / "manifest.json")
    history = prep.paths(batch / "roots")
    root = batch / "training"
    paths = history + [root / "bounded"]
    before = s.intake32.indexes(paths)
    protected = s.intake32.indexes([latest / "bounded"])
    required = set(base["training_indexes"] + base["protected_indexes"] + protected)
    check(
        required <= set(before[:-1]) and len(set(before)) == len(before),
        "missing or repeated exclusions",
    )
    n = s.intake32.verify(root, "training", history, batch, policy=s.read(batch / "policy.json"))
    rows = s.cohort(root, train=True)
    check(len(rows) == n > 0, "incomplete training release")
    output.mkdir(parents=True, exist_ok=False)
    seen = {r["grid"] for r in base["groups"]["train"]}
    retained = []
    duplicate = []
    for row, key in rows:
        r = prep.data.cache((output, "real", (root, row, key)), raster=intake39.raster)
        if r["grid"] in seen:
            duplicate.append(key)
            continue
        retained.append(r)
        seen.add(r["grid"])
    prep.train.validate(dict(**base["groups"], extra=retained))
    check(before == s.intake32.indexes(paths), "changed release")
    prep.o.write(
        output / "manifest.json",
        dict(
            private=True,
            redistribution="deny",
            weight_release="deny",
            license="CC BY-SA 4.0",
            indexes=before,
            rows=retained,
            duplicate=duplicate,
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("batch", "dataset", "latest", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
