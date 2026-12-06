"""Create and verify independent translated axial CAD examples in private storage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from formacad.eval.bench_v1 import sensor
from formacad.kernel import axial_program as program

COUNTS = {"train": 512, "validation": 96, "test": 128}
VERSION = "axial-v1"
STREAM = {"train": 441, "validation": 442, "test": 443}
SHAPES = {
    "center_mm": (3,),
    "pitch_mm": (),
    "points_mm": (512, 3),
    "normals": (512, 3),
    "depth_mm": (3, 64, 64),
    "mask": (3, 64, 64),
}


def require(ok):
    if not ok:
        raise ValueError("invalid or inconsistent axial release")


def seed(split, index):
    require(split in COUNTS and type(index) is int and 0 <= index < COUNTS[split])
    return STREAM[split] * 100000 + index


def recipe(split, index):
    key = seed(split, index)
    classes = np.random.default_rng([key // 4, 1]).permutation(4)
    label = int(classes[index % 4])
    solid = "box" if label < 2 else "cylinder"
    through = bool(label % 2)
    rng = np.random.default_rng([key, 2])
    width, length, height = rng.uniform([36, 36, 14], [108, 108, 80]).tolist()
    if solid == "cylinder":
        length = width
    diameter = float(min(width, length) * rng.uniform(0.16, 0.64))
    depth = height if through else float(height * rng.uniform(0.18, 0.84))
    center = rng.uniform(-25, 25, 3).tolist()
    return program.validate(
        dict(
            solid=solid,
            through=through,
            width=width,
            length=length,
            height=height,
            diameter=diameter,
            depth=depth,
            center=center,
        )
    )


def generate(split, index):
    target = recipe(split, index)
    shape = program.build(target)
    vertices, faces = shape.tessellate(0.01, 0.13)
    tri = np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)]
    return target, sensor.observe(tri, seed(split, index))


def identity(target):
    """Exclude translation, uniform scale and exchange of the two horizontal axes."""
    a, b = sorted([target["width"], target["length"]])
    ratios = [round(x / b, 7) for x in (a, target["height"], target["diameter"], target["depth"])]
    return (target["solid"], target["through"], *ratios)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(root, split, index):
    expected = recipe(split, index)
    with np.load(Path(root) / split / f"{index}.npz", allow_pickle=False) as file:
        require(set(file.files) == set(SHAPES) | {"program"})
        target = json.loads(file["program"].item())
        obs = {k: file[k] for k in SHAPES}
    require(program.validate(target) == expected)
    validate_observation(obs)
    return target, obs


def validate_observation(obs):
    require(set(obs) == set(SHAPES))
    require(
        all(
            v.shape == SHAPES[k]
            and (v.dtype.kind == "b" if k == "mask" else v.dtype.kind in "iuf")
            and np.isfinite(v).all()
            for k, v in obs.items()
        )
    )
    mask = obs["mask"]
    require(
        mask.dtype == bool and mask.any(axis=(1, 2)).all() and (obs["depth_mm"][~mask] == 0).all()
    )
    require(obs["pitch_mm"] > 0 and np.allclose(np.linalg.norm(obs["normals"], axis=1), 1))


def write_one(job):
    root, split, index = job
    target, obs = generate(split, index)
    path = Path(root) / split / f"{index}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, program=json.dumps(target, sort_keys=True, allow_nan=False), **obs
        )
    return split, index, digest(path)


def verify(root):
    root = Path(root)
    path = root / "manifest.json"
    require(digest(path) == (root / "manifest.sha256").read_text().strip())
    meta = json.loads(path.read_text())
    counts = meta["counts"]
    require(
        meta["private"] is True and meta["version"] == VERSION and meta["sensor"] == sensor.SETTINGS
    )
    require(set(counts) == set(COUNTS) == set(meta["files"]))
    seen = set()
    observations = set()
    for split, n in counts.items():
        require(type(n) is int and 0 < n <= COUNTS[split] and n % 4 == 0)
        files = meta["files"][split]
        require(
            len(files) == n
            and {p.name for p in (root / split).iterdir()} == {f"{i}.npz" for i in range(n)}
        )
        labels = np.zeros((2, 2), int)
        for i in range(n):
            require(digest(root / split / f"{i}.npz") == files[i])
            target, obs = load(root, split, i)
            key = identity(target)
            sample = hashlib.sha256(b"".join(obs[k].tobytes() for k in sorted(obs))).digest()
            require(key not in seen and sample not in observations)
            seen.add(key)
            observations.add(sample)
            labels[int(target["solid"] == "box"), int(target["through"])] += 1
        require((labels == n // 4).all())
    return counts


def create(root, workers=1, counts=None):
    root = Path(root).resolve()
    counts = COUNTS if counts is None else counts
    require(not any((parent / ".git").exists() for parent in (root, *root.parents)))
    require(1 <= workers <= 8 and not root.is_relative_to(Path(__file__).resolve().parents[2]))
    require(
        set(counts) == set(COUNTS)
        and all(type(n) is int and 0 < n <= COUNTS[k] and n % 4 == 0 for k, n in counts.items())
    )
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for split in counts:
        (root / split).mkdir(mode=0o700)
    jobs = [(root, split, i) for split, n in counts.items() for i in range(n)]
    files = {split: [None] * n for split, n in counts.items()}
    if workers == 1:
        rows = list(map(write_one, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(write_one, jobs, chunksize=2))
    for split, i, sha in rows:
        files[split][i] = sha
    meta = dict(version=VERSION, private=True, counts=counts, sensor=sensor.SETTINGS, files=files)
    path = root / "manifest.json"
    path.write_text(json.dumps(meta, sort_keys=True, allow_nan=False))
    (root / "manifest.sha256").write_text(digest(path) + "\n")
    return verify(root)


def round_trip_one(target):
    try:
        with TemporaryDirectory() as temp:
            result = program.export(target, Path(temp) / "part")
        actual = result["measured"]
        return max(
            float(np.max(np.abs(np.subtract(actual[k], target[k]))))
            for k in (*program.DIMENSIONS, "center")
        )
    except (ValueError, RuntimeError, OSError, ArithmeticError):
        return None


def verify_step(root, workers=1):
    """Test kernel serialization of known programs only. Discard temporary CAD files."""
    require(1 <= workers <= 8)
    counts = verify(root)
    targets = [recipe(split, i) for split, n in counts.items() for i in range(n)]
    if workers == 1:
        errors = list(map(round_trip_one, targets))
    else:
        with ProcessPoolExecutor(workers) as pool:
            errors = list(pool.map(round_trip_one, targets, chunksize=2))
    valid = [v for v in errors if v is not None]
    return dict(
        stage="STEP round-trip",
        source="known synthetic programs",
        attempted=len(targets),
        passed=len(valid),
        failed=len(targets) - len(valid),
        max_absolute_error_mm=max(valid, default=None),
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "verify", "verify-step"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.action == "create":
        result = create(args.root, args.workers)
    elif args.action == "verify-step":
        result = verify_step(args.root, args.workers)
    else:
        result = verify(args.root)
    print(json.dumps(result, allow_nan=False))
    if result.get("failed"):
        raise SystemExit(1)
