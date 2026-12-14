"""Reproduce the two paired specialist inputs on an isolated synthetic worker.

The transferable tensors describe training crops only. No development
residual table, panel, manifest or checkpoint is required by the worker.
"""

import argparse
from collections import Counter
import os
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from formacad.kernel.axial_program import require
from formacad.models import opening_specialist as model
from scripts import cache_training, check_readability as common, train_specialist as train


def describe(batch, noise):
    owners, windows, labels = batch
    locations = np.array([(w.x, w.y, w.span) for w in windows], dtype="<f8")
    indices = np.array([owners, [w.view for w in windows], labels])
    require(np.array_equal(indices, indices.astype("u1")), "invalid training index")
    return locations, indices.astype("u1"), noise


def restore(locations, indices):
    owners, views, labels = indices.astype(np.int64)
    require(
        locations.shape == (len(labels), 3)
        and len(labels) > 0
        and np.isfinite(locations).all()
        and (locations[:, 2] > 0).all()
        and int(owners.max()) < train.SHARD
        and int(views.max()) < 6
        and int(labels.max()) < len(model.CLASSES),
        "invalid crop",
    )
    windows = [
        model.Window(-1, int(view), *pos)
        for pos, view in zip(locations.tolist(), views, strict=True)
    ]
    return owners, windows, labels


def plan():
    for other, count in ((False, train.COUNT), (True, train.OTHER)):
        for start in range(0, count, train.SHARD):
            yield start, other


def export(root, path):
    folder = root / "specialist"
    source = common.read_unique(root / "train/manifest-192000.json")
    other = common.read_unique(folder / "other/manifest.json")
    jitter = np.asarray(common.read_unique(folder / "jitter.json")["samples"])
    paired = common.read_unique(folder / "windows.json")
    rows = []
    for i, (start, extra) in enumerate(plan()):
        common.cool()
        digest = other[f"shard-{start:06d}.npz"] if extra else source[i]["sha256"]
        rng = np.random.default_rng([train.SEED, start, int(extra)])
        choices = rng.integers(2, size=train.SHARD)
        data = train.read_shard(root, start, extra, digest, choices)
        batch = train.examples(data, start, choices, jitter, rng, extra)
        descriptor = describe(batch, int(rng.integers(2**63 - 1)))
        name = f"windows-{i:04d}.npz"
        original = folder / "windows" / name
        require(common.digest(original) == paired["shards"][name], "changed paired windows")
        with np.load(original, allow_pickle=False) as archive:
            require(np.array_equal(archive["labels"], batch[2]), "label drift")
        rows.append(descriptor)
        if i % 100 == 0:
            print("described", i + 1, flush=True)
    locations, indices, noise = zip(*rows, strict=True)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            locations=np.concatenate(locations),
            indices=np.concatenate(indices, axis=1),
            noise=np.asarray(noise, dtype="<i8"),
            counts=[len(x) for x in locations],
        )


def prepare(root, path):
    start_time = time.monotonic()
    folder = root / "specialist"
    cache = folder / "windows"
    common.folder(cache)
    require(not (folder / "windows.json").exists(), "paired windows already sealed")
    other = common.read_unique(folder / "other/manifest.json")
    with np.load(path, allow_pickle=False) as payload:
        locations, indices, seeds, counts = (
            payload[k] for k in ("locations", "indices", "noise", "counts")
        )
    require(len(seeds) == len(counts) == len(list(plan())), "incomplete training crops")
    totals, shards = Counter(), {}
    sources, annotations = [], []
    begin = 0
    for i, (start, extra) in enumerate(plan()):
        if extra:
            digest = other[f"shard-{start:06d}.npz"]
        else:
            blob = (root / "cache" / f"shard-{start:06d}.zst").read_bytes()
            digest = cache_training.HEADER.unpack_from(blob, 32)[1].hex()
        rng = np.random.default_rng([train.SEED, start, int(extra)])
        data = train.read_shard(root, start, extra, digest, rng.integers(2, size=train.SHARD))
        sources.append(digest)
        end = begin + int(counts[i])
        batch = restore(locations[begin:end], indices[:, begin:end])
        begin = end
        require(np.all((batch[2] == model.CLASSES.index("other")) == extra), "class drift")
        windows = train.paired(data, batch, int(seeds[i]), "cuda")
        require(all(np.isfinite(a).all() for a in windows.values()), "invalid training window")
        out = cache / f"windows-{i:04d}.npz"
        with out.open("wb") as stream:
            np.savez(stream, **windows)
        totals.update(model.CLASSES[k] for k in batch[2])
        shards[out.name] = common.digest(out)
        annotations.append(annotation_digest(windows))
        if i % 100 == 0:
            print("paired", i + 1, begin, flush=True)
    require(begin == len(locations) == indices.shape[1], "unused examples")
    common.freeze(
        folder / "windows.json",
        dict(
            designs=train.COUNT,
            other=train.OTHER,
            counts=dict(totals),
            crops=common.digest(path),
            annotations=annotations,
            sources=sources,
            device=torch.cuda.get_device_name(),
            shards=shards,
            peak_bytes=torch.cuda.max_memory_reserved(),
            seconds=time.monotonic() - start_time,
        ),
    )


def annotation_digest(windows):
    digest = hashlib.sha256()
    for key in ("labels", "meta"):
        a = windows[key]
        digest.update(a.dtype.str.encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def validate(local, remote, sources, annotations, crops):
    """Check capture identity and all labels, centre fractions and mouth sizes.

    Pixel noise need not be bit-identical across GPU architectures. Both
    variants must read the same jointly regenerated and sealed sensor draws.
    """
    require(local["counts"] == remote["counts"], "class count mismatch")
    require(remote["sources"] == sources and remote["crops"] == crops, "wrong synthetic input")
    require(remote["annotations"] == annotations, "changed training annotations")
    require(
        local["shards"].keys() == remote["shards"].keys()
        and len(annotations) == len(sources) == len(local["shards"]),
        "incomplete paired release",
    )
    return sum(remote["shards"][k] == v for k, v in local["shards"].items())


def verify(root, path):
    folder = root / "specialist"
    source = common.read_unique(root / "train/manifest-192000.json")
    other = common.read_unique(folder / "other/manifest.json")
    paired = common.read_unique(folder / "windows.json")
    worker = folder / "regenerated.json"
    remote = common.read_unique(worker)
    annotations, sources = [], []
    for i, (start, extra) in enumerate(plan()):
        common.cool()
        sources.append(other[f"shard-{start:06d}.npz"] if extra else source[i]["sha256"])
        name = f"windows-{i:04d}.npz"
        original = folder / "windows" / name
        require(common.digest(original) == paired["shards"][name], "wrong paired release")
        with np.load(original, allow_pickle=False) as archive:
            annotations.append(annotation_digest(archive))
    same = validate(paired, remote, sources, annotations, common.digest(path))
    common.freeze(
        folder / "equivalence.json",
        dict(
            release=common.digest(folder / "windows.json"),
            source=common.digest(worker),
            same_pixels=same,
            total=len(sources),
            examples=sum(paired["counts"].values()),
        ),
    )
    print("verified sources and annotations", len(sources), "unchanged archives", same, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "prepare", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    require(not (args.root / "selection.json").exists(), "development closed")
    actions = {"export": export, "prepare": prepare, "verify": verify}
    actions[args.action](args.root, args.path)


if __name__ == "__main__":
    main()
