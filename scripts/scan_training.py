"""Re-render the frozen synthetic meshes in two centred poses with paired labels."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import readable
from formacad.eval import scan_frame
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from scripts import check_readability as common


def originals(source, start, expected):
    if source is None:
        for index in range(start, start + readable.SHARD):
            yield readable.sample(index)
        return
    path = readable._path(source, start)
    require(common.digest(path) == expected, "source shard changed")
    with np.load(path, allow_pickle=False) as data:
        triangles = data["clean_triangles"]
        end = 0
        for code, sizes in zip(data["program"], data["sizes"], strict=True):
            lengths = json.loads(sizes)
            end += sum(lengths)
            yield json.loads(code), triangles[end - lengths[-1] : end]
        require(end == len(triangles), "invalid mesh offsets")


def convert(source, start, expected, path):
    pairs = []
    for i, (code, tri) in enumerate(originals(source, start, expected), start):
        pair = []
        for j in range(2):
            label, _, obs = scan_frame.capture(code, tri, [i, j])
            pair.append(dict(program=json.dumps(label, allow_nan=False), **obs))
        pairs.append(pair)
    require(len(pairs) == readable.SHARD, "short shard")
    values = {
        k: [[o[k] for o in pair] for pair in pairs] for k in ("program", *readable.CAMERA_FIELDS)
    }
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, **values)
    tmp.replace(path)


def worker(job):
    source, output, start, expected = job
    path = readable._path(output, start)
    if not path.exists():
        common.cool()
        deadline.bounded(900, convert, source, start, expected, path)
    return dict(start=start, sha256=common.digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="Local Gen-57 shards. Omit to regenerate.")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--temporary", action="store_true", help="No persistent manifest")
    args = parser.parse_args()
    os.umask(0o077)
    require(args.count in (2560, 96000, 192000), "unsupported prefix")
    common.folder(args.output)
    hashes = {}
    if args.source:
        require(args.source.resolve() != args.output.resolve(), "use a separate destination")
        source = common.read_unique(args.source / "manifest-192000.json")
        hashes = {r["start"]: r["sha256"] for r in source}
    jobs = (
        (args.source, args.output, i, hashes[i] if args.source else None)
        for i in range(0, args.count, readable.SHARD)
    )
    rows = []
    for row in common.pooled(worker, jobs, args.workers, common.warm):
        rows.append(row)
        count = len(rows) * readable.SHARD
        if not args.temporary and count in (2560, 96000, 192000):
            common.freeze(args.output / f"manifest-{count}.json", rows)


if __name__ == "__main__":
    main()
