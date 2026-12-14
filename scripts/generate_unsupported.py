"""Generate private clean captures for the specialist's unsupported training class."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from formacad.data import camera, readable, unsupported_shapes
from formacad.eval import scan_frame
from formacad.kernel.axial_program import require
from scripts import check_readability as common


def examples(start, count):
    """Keep the original training archive layout with one pose per example."""
    for i in range(start, start + count):
        common.cool()
        tri, proxy = unsupported_shapes.other(i)
        label, _, clean = scan_frame.capture(proxy, tri, [62, 117_000_000 + i])
        camera.validate_observation(clean)
        yield dict(program=json.dumps(label, allow_nan=False), **clean)


def shard(path, start):
    rows = list(examples(start, readable.SHARD))
    data = {key: np.stack([r[key] for r in rows])[:, None] for key in rows[0]}
    temp = path.with_suffix(f".{os.getpid()}.partial")
    try:
        with temp.open("xb") as stream:
            np.savez_compressed(stream, **data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=20_032)
    args = parser.parse_args()
    require(
        0 < args.count <= 192_000 and args.count % readable.SHARD == 0,
        "expected whole training shards",
    )
    os.umask(0o077)
    common.folder(args.directory)
    started = time.monotonic()
    common.warm()
    seals = {}
    for start in range(0, args.count, readable.SHARD):
        path = args.directory / f"shard-{start:06d}.npz"
        if not path.exists():
            shard(path, start)
        seals[path.name] = common.digest(path)
        print(start + readable.SHARD, round(time.monotonic() - started, 2), flush=True)
    common.freeze(args.directory / "manifest.json", seals)


if __name__ == "__main__":
    main()
