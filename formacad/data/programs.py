"""Compose, execute, STEP-check and capture private synthetic CAD training shards."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.data.camera import CAMERA_FIELDS, validate_observation
from formacad.data.mesh_io import depth_views
from formacad.data.private_io import private_output
from formacad.kernel import program
from formacad.kernel.axial_program import require

HELD = (("polygon", "slot"), ("cylinder", "pocket"), ("box", "countersink"))
SHARD = 256


def compose(index, held=False, attempt=0):
    """Disjoint random streams. Exclude each held pair anywhere in the operation list."""
    rng = random.Random(f"program:v1:{held}:{index}:{attempt}")
    draw = rng.uniform
    mode = 99 if held else index % 100
    pair = HELD[index % len(HELD)] if held else None
    stock = (
        pair[0]
        if held
        else rng.choice(("box", "cylinder"))
        if mode < 55
        else "revolve"
        if mode < 70
        else rng.choice(program.STOCK)
    )
    width, height = draw(54, 111), draw(20, 55)
    length = draw(54, 100) if stock == "box" else width
    if 35 <= mode < 55:
        width, height = draw(86, 112), draw(16, 40)
        length = draw(58, 100) if stock == "box" else width
    if stock == "box":
        ops = [[stock, width, length, height]]
    elif stock == "cylinder":
        ops = [[stock, width, height]]
    elif stock == "polygon":
        ops = [[stock, rng.randint(5, 9), width, height]]
    else:
        height = draw(30, 64)
        ops = [[stock, width, height, width * draw(0.40, 0.68), height * draw(0.25, 0.55)]]
    if mode < 35:
        diameter = min(width, length) * draw(0.22, 0.50)
        ops.append(
            ["blind", "top", 0, 0, diameter, height * draw(0.30, 0.75)]
            if rng.random() < 0.5
            else ["through", "top", 0, 0, diameter]
        )
    elif mode < 55:
        count = rng.choice((2, 3))
        for j in range(count):
            x = -24 + j * 48 / (count - 1) + draw(-1.8, 1.8)
            y, diameter = draw(-15, 15), draw(6, 12)
            depth = height * draw(0.45, 0.82)
            pos = ["top", x, y, diameter]
            blind = rng.random() < 0.5
            if rng.random() < 0.5:
                ops.append(
                    [
                        "counterbore",
                        *pos,
                        depth if blind else 0,
                        diameter + draw(3, 7),
                        depth * draw(0.22, 0.65),
                    ]
                )
            else:
                ops.append(["blind", *pos, depth] if blind else ["through", *pos])
    elif mode >= 70:
        if stock != "revolve" and rng.random() < 0.17:
            ops.append(["draft", draw(1, 5)])
        if rng.random() < 0.20:
            ops.append([rng.choice(program.EDGES), rng.choice(("top", "bottom")), draw(1, 4)])
        kind = pair[1] if held else rng.choice([k for k in program.CUTS if (stock, k) not in HELD])
        face = rng.choice(("top", "top", "top", "bottom", *program.FACES[2:]))
        pattern = (
            rng.choice(program.PATTERNS)
            if face in ("top", "bottom") and rng.random() < 0.23 and stock != "revolve"
            else None
        )
        x, y = draw(-5, 5), draw(-3, 3)
        if pattern:
            x, y = (-11, 0) if pattern == "linear" else (14, 0)
        diameter = draw(6, 11)
        depth = draw(8, 15)
        row = [kind, face, x, y]
        if kind in ("slot", "pocket"):
            row.extend([draw(14, 19), diameter, depth])
        else:
            row.append(diameter)
            if kind in ("counterbore", "countersink"):
                row.extend([rng.choice((depth, 0)), diameter + draw(3, 6), draw(3, 6)])
            elif kind != "through":
                row.append(depth)
        ops.append(row)
        if pattern:
            ops.append(["linear", 2, 22, 0] if pattern == "linear" else ["circular", 3])
        if rng.random() < 0.18:
            ops.append(["yaw", draw(-15, 15)])
    ops.append(["move", *(draw(-30, 30) for _ in range(3))])
    present = {row[0] for row in ops}
    require(
        [item for item in HELD if set(item) <= present] == ([pair] if held else []),
        "combination leaked",
    )
    return ops


def sample(index, held=False):
    with TemporaryDirectory() as temp:
        return _sample(index, held, Path(temp))[0:2]


def _sample(index, held, temp):
    for attempt in range(32):
        recipe = compose(index, held, attempt)
        path = temp / "sample.step"
        try:
            shape = program.build(recipe)
            program.reopen(shape, path)
            return recipe, program.tessellate(shape), attempt
        except Exception:
            if attempt == 31:
                raise
        finally:
            path.unlink(missing_ok=True)


def settings(seed):
    rng = np.random.default_rng([550, seed])
    return tuple(rng.uniform((0.05, 0.02, 0, 0), (0.50, 0.15, 2, 1)).tolist())


def _drop(mask, rate, rng):
    """Remove a contiguous patch around a hit plus uniformly sampled isolated losses."""
    for plane in mask:
        hits = np.flatnonzero(plane)
        count = round(rate * len(hits))
        patch = count // 3
        if patch:
            center = rng.choice(hits)
            dist = (hits // 64 - center // 64) ** 2 + (hits % 64 - center % 64) ** 2
            plane.flat[hits[np.argpartition(dist, patch)[:patch]]] = False
        plane.flat[rng.choice(np.flatnonzero(plane), count - patch, replace=False)] = False


def capture(triangles, seed, noise=None):
    sigma, rate, angle, shift = settings(seed)
    if noise is not None:
        require(0.05 <= noise <= 0.50, "invalid noise")
        sigma = noise
    rng = np.random.default_rng([551, seed])

    def axis():
        vector = rng.standard_normal(3)
        return vector / np.linalg.norm(vector)

    rotation = Rotation.from_rotvec(axis() * math.radians(angle)).as_matrix()
    tri = np.asarray(triangles) @ rotation.T + axis() * shift
    lo, hi = tri.min((0, 1)), tri.max((0, 1))
    center = 5 * np.round((lo + hi) / 10)
    extent = 5 * np.ceil((max(hi - lo) + 8) / 5)
    obs = dict(center_mm=center)
    frame = dict(center_mm=np.zeros(3), extent_mm=[extent] * 3)
    for sign, prefix in ((1, ""), (-1, "negative_")):
        depth, mask, pitch = depth_views(sign * (tri - center), frame)
        if sign < 0:
            depth, mask = -depth[:, ::-1, ::-1], mask[:, ::-1, ::-1].copy()
        _drop(mask, rate, rng)
        depth[mask] += rng.normal(0, sigma, int(mask.sum()))
        depth[~mask] = 0
        obs[prefix + "depth_mm"] = depth
        obs[prefix + "mask"] = mask
        obs["pitch_mm"] = np.asarray(pitch)
    validate_observation(obs)
    return obs


def _write(job):
    directory, start, count = job
    path = directory / f"shard-{start:06d}.npz"
    partial = path.with_suffix(".partial")
    if not path.exists():
        records = []
        with TemporaryDirectory() as temp:
            for i in range(start, start + count):
                recipe, triangles, rejected = _sample(i, False, Path(temp))
                records.append(
                    dict(
                        program=json.dumps(recipe, allow_nan=False),
                        rejected=rejected,
                        **capture(triangles, i),
                    )
                )
        with partial.open("wb") as stream:
            np.savez(stream, **{key: np.stack([r[key] for r in records]) for key in records[0]})
        partial.rename(path)
    with np.load(path, allow_pickle=False) as data:
        require(len(data["program"]) == count, "wrong shard size")
        retries = int(data["rejected"].sum())
    return dict(
        start=start,
        count=count,
        rejected=retries,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def shards(directory):
    for path in sorted(Path(directory).glob("shard-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            yield (
                [json.loads(row) for row in data["program"]],
                {key: data[key] for key in CAMERA_FIELDS},
            )


def verify(directory, count):
    """Audit a contiguous prefix. Exclude translation and yaw when detecting repeats."""
    seen = set()
    operations = Counter()
    retries = 0
    start = 0
    while start < count:
        manifests = list(directory.glob(f"manifest-{start}-*.json"))
        require(len(manifests) == 1, "missing or ambiguous manifest")
        entries = json.loads(manifests[0].read_text())
        require(entries, "empty manifest")
        for entry in entries:
            require(
                entry["start"] == start and 0 < entry["count"] <= SHARD, "noncontiguous release"
            )
            path = directory / f"shard-{start:06d}.npz"
            require(
                hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], "changed shard"
            )
            with np.load(path, allow_pickle=False) as data:
                require(
                    set(data.files) == set(CAMERA_FIELDS) | {"program", "rejected"}, "wrong fields"
                )
                labels = data["program"]
                rejected = data["rejected"]
                views = {key: data[key] for key in CAMERA_FIELDS}
            require(
                all(len(rows) == entry["count"] for rows in [labels, rejected, *views.values()]),
                "wrong count",
            )
            require(int(sum(rejected)) == entry["rejected"], "wrong rejection count")
            retries += entry["rejected"]
            for i, label in enumerate(labels):
                code = program.validate(json.loads(label))
                require(
                    0 <= rejected[i] < 32 and code == compose(start + i, False, int(rejected[i])),
                    "changed composition",
                )
                require(
                    not any(set(pair) <= {row[0] for row in code} for pair in HELD),
                    "held pair in training",
                )
                validate_observation({key: rows[i] for key, rows in views.items()})
                operations.update(row[0] for row in code)
                signature = json.dumps([row for row in code if row[0] not in ("move", "yaw")])
                digest = hashlib.sha256(signature.encode()).digest()
                require(digest not in seen, "duplicate program modulo placement")
                seen.add(digest)
            start += entry["count"]
    require(start == count, "unexpected release size")
    return dict(valid=start, rejected=retries, operations=dict(operations), held_pair_leaks=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--verify", action="store_true", help="verify a prefix of --count training rows"
    )
    args = parser.parse_args()
    os.umask(0o077)
    directory = args.directory
    require(args.start >= 0 and args.count > 0, "invalid range")
    if args.verify:
        require(args.start == 0, "verify from the beginning")
        print(json.dumps(verify(directory, args.count), sort_keys=True))
        return
    if not directory.exists():
        private_output(directory)
    require(
        not any(
            (parent / ".git").exists()
            for parent in (directory.resolve(), *directory.resolve().parents)
        ),
        "private directory required",
    )
    stop = args.start + args.count
    manifest = directory / f"manifest-{args.start}-{stop}.json"
    require(not manifest.exists(), "already sealed, use --verify")
    if args.start:
        verify(directory, args.start)
    jobs = [(directory, i, min(SHARD, stop - i)) for i in range(args.start, stop, SHARD)]
    expected = {i for _, i, _ in jobs}
    require(
        all(
            i < args.start or i in expected
            for i in (int(path.stem.split("-")[1]) for path in directory.glob("shard-*.npz"))
        ),
        "overlapping shard ranges",
    )
    with ProcessPoolExecutor(args.workers) as pool:
        results = []
        for result in pool.map(_write, jobs):
            results.append(result)
            print(sum(item["count"] for item in results), flush=True)
    manifest.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
