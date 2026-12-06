"""Rebuild private registered observations and independent 64³ labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

from . import field26, field26_train, field27_train, fusion38_prepare
from . import intake39, observations23, pairs33, organic16 as o, segment35 as s
from .organic16_mesh import check, targets


def fingerprint(mask):
    return o.digest(np.packbits(mask).tobytes())


def procedural(index, test):
    rng = np.random.default_rng([39, int(test), index])
    solid = field27_train.thin(rng) if index % 3 == 2 else field26_train.geometry(rng, index % 3)
    obs = (*field26_train.sensors(solid, rng, 2048), np.zeros(3), np.ones(3))
    truth = solid(field26.grid(64).reshape(-1, 3)).reshape((64,) * 3)
    return obs, truth, fingerprint(truth), None


def actual(root, row, key):
    tri = s.learn18_data.triangles(root, row)
    meta, arrays = targets(tri)
    check(meta["normalized_sha256"] == key, "changed source")
    obs = observations23.frame(arrays)
    truth = intake39.raster(tri, *obs[3:], 64)
    genus = 1 - (2 * meta["vertices"] - meta["faces"]) // 4
    return obs, truth, key, [1, genus, 0]


def prepare(job):
    directory, group, args = job
    obs, truth, key, source = (procedural if group.startswith("generated") else actual)(*args)
    check(truth.any(), "empty target")
    p, n, c, center, span = obs
    path = directory / (key + ".npz")
    with path.open("xb") as f:
        np.savez(f, points=p, normals=n, cameras=c, center=center, span=span, truth=truth)
    print(group, key, flush=True)
    return dict(
        group=group,
        key=key,
        source=source,
        grid=fingerprint(truth),
        sha256=o.digest(path.read_bytes()),
    )


def read(folder, row):
    path = folder / (row["key"] + ".npz")
    check(o.digest(path.read_bytes()) == row["sha256"], "changed capture")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def identities(row, key):
    return sorted(o.digest(json.dumps(pair).encode()) for pair in pairs33.identities(row, key))


def validate(rows):
    check(
        rows and all(len({r[k] for r in rows}) == len(rows) for k in ("key", "grid")),
        "duplicate geometry or empty set",
    )

    protected = set()
    for row in rows:
        check(
            row["group"] in ("real_train", "real_test", "generated_train", "generated_test"),
            "unknown split",
        )
        if row["group"] == "real_test":
            ids = set(row["identities"])
            check(ids and not ids & protected, "overlapping evaluation identities")
            protected.update(ids)
    for row in rows:
        if row["group"] == "real_train":
            check(
                row["identities"] and not set(row["identities"]) & protected, "protected identity"
            )


def run(output, training, evaluation, generated, tests, workers):
    # Operate only on previously verified releases. Preserve release hashes and
    # every parent identity for downstream split checks, including reused tests.
    def members(roots, train):
        return [
            (root, row, fp)
            for root in roots
            for row, fp in (s if train else intake39).cohort(root, train=train)
        ]

    train = members(training, True)
    test = members(evaluation, False)
    fusion38_prepare.separate(train, test)
    roots = [r / "bounded" for r in training + evaluation]
    before = s.intake32.indexes(roots)
    output.mkdir(parents=True, mode=0o700)
    jobs = [(output, "real_train", r) for r in train] + [(output, "real_test", r) for r in test]
    for split, n in ((False, generated), (True, tests)):
        jobs.extend(
            (output, "generated_test" if split else "generated_train", (i, split)) for i in range(n)
        )
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(prepare, jobs))
    for item, (_, row, key) in zip(rows, train + test):
        item["identities"] = identities(row, key)
    validate(rows)
    check(before == s.intake32.indexes(roots), "changed releases")
    o.write(
        output / "manifest.json",
        dict(
            private=True,
            redistribution="deny",
            weight_release="deny",
            training_indexes=before[: len(training)],
            protected_indexes=before[len(training) :],
            rows=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("training", "evaluation"):
        parser.add_argument("--" + name, type=Path, action="append", default=[])
    parser.add_argument("--generated", type=int, default=0)
    parser.add_argument("--tests", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
