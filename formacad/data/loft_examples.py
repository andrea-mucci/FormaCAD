"""Recreate the reviewed development split and observations without reading human prompts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

import formacad.models.profile_learning as profile_learning_module
import formacad.data.profile_examples as profile_examples_module
import formacad.data.sources as sources_module
from formacad.kernel.profile_geometry import describe, descriptors, normalize, sample


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=sources_module.unique)


def verified(previous, mapper):
    ledger = read(previous / "split.json")
    report = read(previous / "summary.json")
    sources_module.check(
        sources_module.digest((previous / "split.json").read_bytes()) == report["split_sha256"],
        "changed split",
    )
    sources_module.check(
        sources_module.digest((previous / "model.pt").read_bytes()) == report["weights_sha256"],
        "changed comparator",
    )
    roots = []
    prior = set()
    for item in ledger["inventories"]:
        root = Path(item["path"])
        inventory = root / "inventory.jsonl"
        sources_module.check(
            sources_module.digest(inventory.read_bytes()) == item["sha256"], "changed inventory"
        )
        roots.append(root)
        if item["prior"]:
            prior.update(sources_module.inventory(inventory))
    rows, paths, fp, sig = profile_examples_module.inspect_all(roots, mapper)
    actual = profile_examples_module.split(rows, fp, sig, ledger["coarse_families"], prior)
    sources_module.check(
        actual == {k: v for k, v in ledger.items() if k != "inventories"}, "split replay failed"
    )
    return ledger, paths, report


def observations(job):
    training, i, root, row = job
    sources_module.check(
        not training or row.get("intended_use") != "evaluation_only", "evaluation-only release"
    )
    tri = profile_examples_module.triangles(root, row)
    # Caption supervision comes from a fresh sample in a separate RNG stream.
    label = describe(sample(normalize(tri), np.random.default_rng(1900), 8192)[:, :3])
    if training:
        rng = np.random.default_rng([1801, i])
        pairs = [
            profile_learning_module.pair(tri, rng, j > 0)
            for j in range(profile_learning_module.POSES)
        ]
    else:
        pairs = [
            profile_learning_module.pair(tri, np.random.default_rng([1850 + j, i]), j > 0)
            for j in range(profile_learning_module.TRIALS + 1)
        ]
    return [descriptors(*p)[:2] for p in pairs], label


def collect(keys, paths, rows, training, mapper):
    items = []
    jobs = [(training, i, paths[k], rows[k]) for i, k in enumerate(keys)]
    for i, item in enumerate(mapper(observations, jobs), 1):
        items.append(item)
        if i % 25 == 0:
            print("Prepared", i, "of", len(keys), flush=True)
    x, y = zip(*items)
    return dict(stats=np.asarray(x, dtype="f4"), labels=np.asarray(y, dtype="f4"))


def executor(workers):
    if workers == 1:
        return nullcontext(None)
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def prepare(previous, output, workers):
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    with executor(workers) as pool:
        mapper = pool.map if pool else map
        ledger, paths, report = verified(previous, mapper)
        digests = {}
        for name in ("train", "holdout"):
            arrays = collect(ledger[name], paths, ledger["accepted"], name == "train", mapper)
            path = output / (name + ".npz")
            np.savez_compressed(path, **arrays)
            digests[name] = sources_module.digest(path.read_bytes())
    sources_module.write(
        output / "manifest.json",
        dict(
            schema="formacad.private.observations19.v1",
            previous=str(previous.resolve()),
            split_sha256=report["split_sha256"],
            digests=digests,
        ),
    )


def arrays(root, name):
    manifest = read(root / "manifest.json")
    sources_module.check(
        manifest["schema"] == "formacad.private.observations19.v1", "invalid cache"
    )
    path = root / (name + ".npz")
    sources_module.check(
        sources_module.digest(path.read_bytes()) == manifest["digests"][name],
        "changed observations",
    )
    with np.load(path, allow_pickle=False) as data:
        return data["stats"], data["labels"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    os.umask(0o077)
    prepare(args.previous, args.output, args.workers)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {"old": "profile_learning_module", "records": "profile_examples_module", "o": "sources_module"},
)
