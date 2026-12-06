"""Replay ordered private exclusions and create point/depth training and test grids."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

from . import field37_train as old, fusion38_data as data, fusion38_train as train
from . import organic16 as o, pairs33, segment35 as s
from .organic16_mesh import check


def paths(path):
    return [Path(v) for v in path.read_text().splitlines()]


def git_rows(batch, previous, training):
    root = batch / "evaluation"
    history = paths(batch / "evaluation-roots")
    before = s.intake32.indexes(history + [root / "bounded"])
    seen = set(before[:-1])
    check(len(seen) == len(history) and set(previous) <= seen, "missing earlier exclusions")
    for index, prior in training:
        # Later training releases must themselves have excluded this test.
        check(index in seen or before[-1] in prior, "unprotected evaluation")
    count = s.intake32.verify(
        root, "evaluation_only", history, batch, policy=s.read(batch / "evaluation-policy.json")
    )
    rows = s.cohort(root, train=False)
    check(
        len(rows) == count > 0 and before == s.intake32.indexes(history + [root / "bounded"]),
        "changed Git evaluation",
    )
    return [(root, r, fp) for r, fp in rows], before[-1]


def separate(training, tests):
    blocked = set()
    for _, row, fp in tests:
        ids = pairs33.identities(row, fp)
        check(not ids & blocked, "overlapping evaluation identities")
        blocked.update(ids)
    for _, row, fp in training:
        pairs33.eligible(row, fp, blocked)


def manifest(groups, meta):
    # Distinct source meshes can rasterize to identical labels. Keep the
    # earliest training example and preserve every release in exclusions.
    seen = set()
    excluded = []
    kept = []
    for row in groups["train"]:
        if row["grid"] in seen:
            excluded.append(row["key"])
        else:
            kept.append(row)
            seen.add(row["grid"])
    check(meta["training_meshes"] == [r["key"] for r in groups["train"]], "changed training order")
    groups = dict(groups, train=kept)
    meta = dict(meta, training_meshes=[r["key"] for r in kept], duplicate_training_grids=excluded)
    train.validate(groups)
    check(
        meta["training_meshes"] == [r["key"] for r in groups["train"]]
        and set(meta["test_meshes"])
        == {
            r["key"]
            for name, rows in groups.items()
            if name not in ("train", "generated_train", "generated_test")
            for r in rows
        },
        "unexpected cached records",
    )
    return dict(
        **meta,
        groups=groups,
        private=True,
        license="CC BY-SA 4.0",
        redistribution="deny",
        weight_release="deny",
        retrospective_real=True,
    )


def run(batch, evaluation, git, output, workers):
    batches = [(r / "training", r, r / "policy.json", r / "roots") for r in batch]
    training, tests, snapshots, meta = old.sources(batches, evaluation)
    groups = {"train": training}
    for root, _ in evaluation:
        check(
            root.name not in groups
            and root.name not in ("git", "generated_train", "generated_test"),
            "duplicate or reserved cohort name",
        )
        groups[root.name] = [item for item in tests if item[0] == root]
    groups["git"], index = git_rows(
        git, meta["protected_indexes"], [(v[-1], v[:-1]) for _, v in snapshots]
    )
    tests.extend(groups["git"])
    separate(training, tests)
    meta["protected_indexes"].append(index)
    meta["test_meshes"].extend(fp for _, _, fp in groups["git"])
    output.mkdir(parents=True)
    cache = output / "cache"
    cache.mkdir()
    jobs = {k: [(cache, "real", r) for r in rows] for k, rows in groups.items()}
    for split, n in (("train", 96), ("test", 18)):
        jobs["generated_" + split] = [(cache, "generated", (i, split == "test")) for i in range(n)]
    with ProcessPoolExecutor(workers) as pool:
        records = {k: list(pool.map(data.cache, items)) for k, items in jobs.items()}
    for paths_, before in snapshots:
        check(s.intake32.indexes(paths_) == before, "changed sources")
    o.write(output / "manifest.json", manifest(records, meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, action="append", required=True)
    parser.add_argument("--evaluation", type=Path, nargs=2, action="append", required=True)
    parser.add_argument("--git", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
