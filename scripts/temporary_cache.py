"""Rebuild portable synthetic training shards from code on a temporary worker.

Use cache_training.binding(cache, cache, count, True) to compare the aggregate
original-byte digest with the local release before fitting. No manifest transfer.
"""

import argparse
import os
from pathlib import Path
import tempfile
from scripts import cache_training as cache, scan_training, check_readability as common


def generate(job):
    directory, start = job
    name = f"shard-{start:06d}"
    path = directory / (name + ".zst")
    if not path.exists():
        common.cool()
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / (name + ".npz")
            scan_training.convert(None, start, None, raw)
            cache.build((Path(tmp), directory, start))
    blob = path.read_bytes()
    return cache.inspect(blob, cache.HEADER.unpack_from(blob, 32)[2:5])[0].hex()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--temporary", action="store_true", required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    common.folder(args.directory)
    jobs = ((args.directory, i) for i in range(0, 192000, 64))
    for _ in common.pooled(generate, jobs, args.workers, common.warm):
        pass
    print(cache.binding(args.directory, args.directory, 192000, True)[0])
