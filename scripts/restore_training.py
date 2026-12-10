"""Reconstruct local scan_training NPZs from lossless paired caches.

Retain the sealed prefix. Verify each new NPZ against the source-byte digest
before publishing it. Existing shards must match and are never overwritten.
Run verify_aligned afterwards to rehash both complete releases and check splits.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from formacad.data import camera
from formacad.data.private_io import read_unique
from scripts import cache_training as cache


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def restore(source, target):
    """The original host stamp validates the envelope, never a local file identity."""
    blob = source.read_bytes()
    stamp = cache.HEADER.unpack_from(blob, 32)[2:5]
    expected, _, _ = cache.inspect(blob, stamp)
    if not target.exists():
        poses = [cache.decode(blob, np.full(cache.BATCH, j), stamp) for j in (0, 1)]
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            # Preserve the original scan_training.convert member order, dtype
            # and C layout. Hash the entire saved archive, including ZIP headers.
            with tmp.open("wb") as stream:
                np.savez(
                    stream,
                    **{
                        name: np.ascontiguousarray(np.stack([pose[name] for pose in poses], axis=1))
                        for name in ("program", *camera.CAMERA_FIELDS)
                    },
                )
            cache.require(digest(tmp) == expected, "reconstructed archive differs from source")
            try:
                os.link(tmp, target)
                return expected.hex()
            except FileExistsError:
                pass
        finally:
            tmp.unlink(missing_ok=True)
    cache.require(digest(target) == expected, "existing archive conflicts with source")
    return expected.hex()


def publish(path, rows):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(json.dumps(rows, sort_keys=True, allow_nan=False))
        try:
            os.link(tmp, path)
        except FileExistsError:
            cache.require(read_unique(path) == rows, "existing release differs")
    finally:
        tmp.unlink(missing_ok=True)


def run(source, output, start, count, wait=False):
    cache.require(
        0 <= start < count <= 192000 and start % cache.BATCH == count % cache.BATCH == 0,
        "invalid range",
    )
    output = output.resolve()
    cache.require(
        not any((p / ".git").exists() for p in (output, *output.parents)), "private output required"
    )
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = read_unique(output / f"manifest-{start}.json") if start else []
    cache.require(
        [r["start"] for r in rows] == list(range(0, start, cache.BATCH)), "missing prefix"
    )
    for i in range(start, count, cache.BATCH):
        target, packed = cache.paths(output, source, i)
        while wait and not packed.exists():
            time.sleep(10)
        rows.append(dict(start=i, sha256=restore(packed, target)))
        if (i + cache.BATCH - start) % (16 * cache.BATCH) == 0:
            print("verified through", i + cache.BATCH, flush=True)
    publish(output / f"manifest-{count}.json", rows)
    print("verified additions", count - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--start", type=int, default=96000, help="size of already sealed local prefix"
    )
    parser.add_argument("--count", type=int, default=192000)
    parser.add_argument(
        "--wait", action="store_true", help="wait for atomic publication of each cache file"
    )
    os.umask(0o077)
    run(**vars(parser.parse_args()))
