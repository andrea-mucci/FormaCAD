"""Generate a private release of synthetic upright stocks with independent circular cuts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import opposing
from formacad.data.private_io import private_output
from formacad.data.axial_examples import digest
from formacad.kernel import compound_stock
from formacad.kernel.axial_program import require

VERSION = "compound-visible-v1"
COUNTS = dict(train=512, validation=96, test=128)
STREAM = dict(train=461, validation=462, test=463)
FIELDS = ("center_mm", "pitch_mm", "mask", "depth_mm", "negative_mask", "negative_depth_mm")


def seed(split, index):
    require(
        split in COUNTS and type(index) is int and 0 <= index < COUNTS[split], "invalid split index"
    )
    return STREAM[split] * 10000 + index


def recipe(split, index):
    return draw(seed(split, index), index)


def draw(seed_value, index):
    """Draw outside a release only with a separate, explicit random stream."""
    rng = np.random.default_rng(seed_value)
    count = 2 + index % 2
    box = bool(index // 2 % 2)
    width = float(rng.uniform(86, 112))
    length = float(rng.uniform(58, 100)) if box else width
    height = float(rng.uniform(16, 40))
    groups = {}
    for position, x in enumerate(np.linspace(-24, 24, count)):
        pilot = float(rng.uniform(6, 12))
        depth = float(rng.uniform(0.45, 0.82) * height)
        step = dict(
            diameter=pilot + float(rng.uniform(3, 7)), depth=float(rng.uniform(0.22, 0.65) * depth)
        )
        offset = [float(x + rng.uniform(-1.8, 1.8)), float(rng.uniform(-15, 15))]
        groups[f"cut_{position}"] = dict(
            diameter=pilot,
            depth="through" if rng.integers(2) else depth,
            counterbore=step if rng.integers(2) else None,
            offsets=[offset],
        )
    return compound_stock.validate(
        dict(
            schema=compound_stock.SCHEMA,
            solid="box" if box else "cylinder",
            width=width,
            length=length,
            height=height,
            center=rng.uniform(-35, 35, 3).tolist(),
            groups=groups,
        )
    )


def signature(program):
    """Left to right, encode blind/plain=0, through/plain=1, blind/stepped=2, through/stepped=3."""
    circles = sorted(compound_stock.cuts(program), key=lambda cut: cut[0])
    return tuple(int(through) + 2 * int(step is not None) for *_, through, step in circles)


def identity(program):
    # Conservative collision guard. Ignore placement, feature order, translation and scale.
    extent = max(program["width"], program["length"])

    def ratio(value):
        return round(value / extent, 6)

    profiles = sorted(
        (ratio(radius), ratio(depth), through, ratio(step["diameter"]) if step else 0)
        for _, _, _, radius, depth, through, step in compound_stock.cuts(program)
    )
    return (
        program["solid"],
        ratio(min(program["width"], program["length"])),
        ratio(program["height"]),
        tuple(profiles),
    )


def generate(split, index):
    program = recipe(split, index)
    vertices, faces = compound_stock.build(program).tessellate(0.01, 0.13)
    tri = np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)]
    _, obs = opposing.capture_triangles(tri, seed(split, index))
    return program, {key: obs[key] for key in FIELDS}


def write(job):
    root, split, index = job
    target, obs = generate(split, index)
    path = root / split / f"{index}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, program=json.dumps(target, sort_keys=True, allow_nan=False), **obs
        )
    return digest(path)


def load(root, split, index):
    expected = recipe(split, index)
    with np.load(Path(root) / split / f"{index}.npz", allow_pickle=False) as row:
        require(
            set(row.files) == set(FIELDS) | {"program"}
            and json.loads(row["program"].item()) == expected,
            "unexpected release record",
        )
        obs = {key: row[key] for key in FIELDS}
    opposing.validate_observation(obs)
    return expected, obs


def verify(root, counts=None):
    counts = COUNTS if counts is None else counts
    root = Path(root)
    manifest = root / "manifest.json"
    require(digest(manifest) == (root / "manifest.sha256").read_text().strip(), "changed release")
    meta = json.loads(manifest.read_text())
    require(
        meta["version"] == VERSION
        and meta["private"] is True
        and meta["counts"] == counts
        and set(meta["files"]) == set(counts),
        "unexpected release",
    )
    seen = {identity(compound_stock.example(i)) for i in range(72)}
    observations = set()
    for split, n in counts.items():
        hashes = meta["files"][split]
        require(
            len(hashes) == n
            and set((root / split).iterdir()) == {root / split / f"{i}.npz" for i in range(n)},
            "incomplete split",
        )
        for i, expected in enumerate(hashes):
            require(digest(root / split / f"{i}.npz") == expected, "changed observation")
            target, obs = load(root, split, i)
            key = identity(target)
            sample = hashlib.sha256(b"".join(obs[field].tobytes() for field in FIELDS)).digest()
            require(key not in seen and sample not in observations, "duplicate design or capture")
            seen.add(key)
            observations.add(sample)
    return digest(manifest)


def create(root, workers=1, counts=None):
    counts = COUNTS if counts is None else counts
    require(
        set(counts) == set(COUNTS)
        and all(type(n) is int and 0 < n <= COUNTS[k] for k, n in counts.items())
        and 1 <= workers <= 8,
        "invalid release size",
    )
    root = Path(root)
    private_output(root)
    for split in counts:
        (root / split).mkdir(mode=0o700)
    jobs = [(root, split, i) for split, n in counts.items() for i in range(n)]
    files = {k: [] for k in counts}
    if workers == 1:
        hashes = list(map(write, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            hashes = list(pool.map(write, jobs, chunksize=4))
    for (_, split, _), sha in zip(jobs, hashes, strict=True):
        files[split].append(sha)
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(dict(private=True, version=VERSION, counts=counts, files=files), sort_keys=True)
    )
    (root / "manifest.sha256").write_text(digest(manifest) + "\n")
    verify(root, counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        create(args.root, args.workers)
    except Exception:
        raise SystemExit(
            "Compound release failed. Check destination, dependencies and integrity locally."
        ) from None
    print(json.dumps(COUNTS))


if __name__ == "__main__":
    main()
