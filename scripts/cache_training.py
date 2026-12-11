"""Lossless local cache for paired 128-pixel synthetic training shards.

Each pose is an independent zstd frame. Subtraction on uint32 bit patterns
is reversible even for subnormals and signed zero. Decode only the requested
64 of 128 records. Retain the source NPZ files. No manifest is produced.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
from io import BytesIO
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

from formacad.data.private_io import read_unique

BATCH = 64
MAGIC = b"FCACHE01"
HEADER = struct.Struct("<8s32sQQQI128I")
SHAPE = (3, 128, 128)
DEPTH = ("depth_mm", "negative_depth_mm")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def dtype(chars):
    require(1 <= chars <= 8192, "invalid program width")
    return np.dtype(
        [
            ("program", f"<U{chars}"),
            ("center_mm", "<f8", (3,)),
            ("pitch_mm", "<f8"),
            ("mask", "?", SHAPE),
            ("negative_mask", "?", SHAPE),
            ("depth_mm", "<u4", SHAPE),
            ("negative_depth_mm", "<u4", SHAPE),
        ]
    )


def encode(raw, source_stamp):
    from compression import zstd

    with np.load(BytesIO(raw), allow_pickle=False) as data:
        fields = {name: data[name] for name in data.files}
    chars = fields["program"].dtype.itemsize // 4
    records = np.empty((BATCH, 2), dtype=dtype(chars))
    require(set(fields) == set(records.dtype.names), "unexpected shard fields")
    for name, value in fields.items():
        dest = records[name]
        expected = np.dtype("<f4") if name in DEPTH else dest.dtype
        require(value.dtype == expected and value.shape == dest.shape, "unexpected shard layout")
        if name in DEPTH:
            bits = value.view("<u4")
            dest[..., 0] = bits[..., 0]
            np.subtract(bits[..., 1:], bits[..., :-1], out=dest[..., 1:])
        else:
            dest[...] = value
    frames = [zstd.compress(memoryview(row).cast("B"), level=1) for row in records.flat]
    header = HEADER.pack(
        MAGIC, hashlib.sha256(raw).digest(), *source_stamp, chars, *map(len, frames)
    )
    body = header + b"".join(frames)
    blob = hashlib.sha256(body).digest() + body
    for j in (0, 1):
        decoded = decode(blob, np.full(BATCH, j), source_stamp)
        for name, value in fields.items():
            ref = value[:, j]
            result = decoded[name]
            require(
                result.dtype == ref.dtype
                and result.shape == ref.shape
                and np.array_equal(
                    np.ascontiguousarray(result).view(np.uint8).reshape(BATCH, -1),
                    np.ascontiguousarray(ref).view(np.uint8).reshape(BATCH, -1),
                ),
                "lossless cache verification failed",
            )
    return blob


def inspect(blob, source_stamp):
    body = memoryview(blob)[32:]
    require(hashlib.sha256(body).digest() == blob[:32], "changed cache content")
    magic, digest, inode, size, mtime, chars, *sizes = HEADER.unpack_from(body)
    require(magic == MAGIC and (inode, size, mtime) == source_stamp, "stale cache")
    ends = np.cumsum([HEADER.size, *sizes])
    require(ends[-1] == len(body) and min(sizes) > 0, "invalid frame lengths")
    return digest, dtype(chars), ends


def decode(blob, choices, source_stamp):
    from compression import zstd

    _, layout, ends = inspect(blob, source_stamp)
    choices = np.asarray(choices)
    require(
        choices.shape == (BATCH,)
        and choices.dtype.kind in "iu"
        and np.all(choices <= 1)
        and np.all(choices >= 0),
        "invalid pose choices",
    )
    body = memoryview(blob)[32:]
    data = np.empty(BATCH, dtype=layout)
    storage = data.view(np.uint8).reshape(BATCH, -1)
    for i, k in enumerate(2 * np.arange(BATCH) + choices):
        frame = body[ends[k] : ends[k + 1]]
        require(zstd.get_frame_info(frame).decompressed_size == layout.itemsize, "wrong pose size")
        storage[i] = np.frombuffer(zstd.decompress(frame), np.uint8)
    fields = {name: data[name] for name in layout.names}
    for name in DEPTH:
        bits = fields[name]
        np.cumsum(bits, axis=-1, dtype="<u4", out=bits)
        fields[name] = bits.view("<f4")
    return fields


def paths(source, cache, start):
    name = f"shard-{start:06d}"
    return source / (name + ".npz"), cache / (name + ".zst")


def build(job):
    source, cache, start = job
    raw, target = paths(source, cache, start)
    before = stamp(raw)
    if target.exists():
        digest, _, _ = inspect(target.read_bytes(), before)
        return digest, target.stat().st_size
    blob = encode(raw.read_bytes(), before)
    require(stamp(raw) == before, "source changed during cache creation")
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(blob)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        require(tmp.read_bytes() == blob, "cache write mismatch")
        try:
            os.link(tmp, target)
        except FileExistsError:
            require(target.read_bytes() == blob, "conflicting cache")
    finally:
        tmp.unlink(missing_ok=True)
    return inspect(blob, before)[0], len(blob)


def binding(source, cache, count, derive):
    """Authenticate each complete compressed file once before starting CUDA."""
    starts = list(range(0, count, BATCH))
    if not derive:
        manifest = read_unique(source / f"manifest-{count}.json")
        require([r["start"] for r in manifest] == starts, "incomplete release")
    hashes = hashlib.sha256()
    stamps = {}
    for i, start in enumerate(starts):
        raw, target = paths(source, cache, start)
        # A temporary worker can consume the authenticated compressed shards
        # directly. No source path, manifest or uncompressed duplicate is needed.
        portable = derive and source == cache
        before = stamp(target)
        blob = target.read_bytes()
        original = HEADER.unpack_from(blob, 32)[2:5] if portable else stamp(raw)
        digest, _, _ = inspect(blob, original)
        pair = original, before
        require(
            (original if portable else stamp(raw), stamp(target)) == pair, "changed training input"
        )
        if not derive:
            require(manifest[i]["sha256"] == digest.hex(), "wrong source binding")
        hashes.update(digest)
        stamps[start] = pair
    return hashes.hexdigest(), stamps


def load(source, cache, start, pair, choices):
    raw, target = paths(source, cache, start)
    require(
        (pair[0] if source == cache else stamp(raw), stamp(target)) == pair,
        "changed training input",
    )
    fields = decode(target.read_bytes(), choices, pair[0])
    require(
        (pair[0] if source == cache else stamp(raw), stamp(target)) == pair,
        "changed training input",
    )
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "--count", type=int, required=True, help="exclusive design limit, multiple of 64"
    )
    parser.add_argument("--start", type=int, default=0, help="inclusive first design")
    parser.add_argument(
        "--available", action="store_true", help="stop at the first unpublished raw shard"
    )
    parser.add_argument(
        "--temporary",
        action="store_true",
        help="explicit temporary host mode, neither mode writes a manifest",
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    require(
        0 <= args.start < args.count <= 192000
        and args.start % BATCH == args.count % BATCH == 0
        and args.workers > 0,
        "invalid bounds",
    )
    cache = args.cache.resolve()
    require(
        not any((p / ".git").exists() for p in (cache, *cache.parents)), "private cache required"
    )
    os.umask(0o077)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)

    def jobs():
        for i in range(args.start, args.count, BATCH):
            if args.available and not paths(args.source, cache, i)[0].exists():
                break
            yield args.source, cache, i

    end = args.start
    size = 0
    hashes = hashlib.sha256()
    with ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext() as pool:
        results = (
            pool.map(build, jobs(), buffersize=2 * args.workers) if pool else map(build, jobs())
        )
        for digest, n in results:
            hashes.update(digest)
            size += n
            end += BATCH
            if (end - args.start) % (32 * BATCH) == 0:
                print("through", end, "bytes", size, flush=True)
    print("range", args.start, end, "bytes", size, "binding", hashes.hexdigest())


if __name__ == "__main__":
    main()
