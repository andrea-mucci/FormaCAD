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


HOLDOUTS = tuple("-".join(pair) for pair in HELD) + ("three-kinds", "circular-five")
MAX_ATTEMPTS = 256


def holdouts(code):
    """Split on the editable program, before pattern expansion."""
    cuts = [row[0] for row in code if row[0] in program.CUTS]
    flags = [
        *(code[0][0] == stock and kind in cuts for stock, kind in HELD),
        len(cuts) == len(set(cuts)) == 3,
        ["circular", 5] in code,
    ]
    return tuple(label for label, flag in zip(HOLDOUTS, flags, strict=True) if flag)


def legacy_envelope(code):
    """Conservative superset of the three old stock families for the 15% cap."""
    stock = code[0][0]
    features = [row for row in code[1:-1] if row[0] not in ("yaw", *program.PATTERNS)]
    if stock == "revolve":
        return not features
    return (
        stock in ("box", "cylinder")
        and len(features) >= 1
        and all(
            row[0] in ("blind", "through", "counterbore") and row[1] in ("top", "bottom")
            for row in features
        )
    )


def _cut(rng, kind, face, spans, repeat):
    """Sample in the local face frame. The kernel rejects missed or ineffective cuts."""
    u, v, thickness = spans
    draw = rng.uniform
    span = min(u, v)
    # Include small features even on large stock. Bias repeats towards smaller tools
    # so multi-instance patterns can fit. Full size and depth ranges remain reachable.
    size = 4 + (0.45 * span - 4) * rng.random() ** (2 if repeat else 1)
    x, y = (0, 0) if rng.random() < 0.18 else (draw(-u / 2, u / 2), draw(-v / 2, v / 2))
    if repeat and repeat[0] == "linear":
        n = repeat[1]
        # Draw two endpoints anywhere on the face. Keep the first endpoint canonical
        # to avoid learning arbitrary reversals of the same line.
        end = (draw(-u / 2, u / 2), draw(-v / 2, v / 2))
        (x, y), (ex, ey) = sorted(((x, y), end))
        repeat.extend([(ex - x) / (n - 1), (ey - y) / (n - 1)])
    elif repeat:
        radius = draw(size / 2, span / 2)
        phase = draw(0, math.tau / repeat[1])
        x, y = radius * math.cos(phase), radius * math.sin(phase)
    row = [kind, face, x, y]
    depth = draw(2, thickness)
    if kind in ("slot", "pocket"):
        other = draw(4, 0.45 * span)
        if kind == "slot":
            size, other = max(size, other), min(size, other)
        row.extend([size, other, depth])
    elif kind in ("counterbore", "countersink"):
        pilot = draw(4, size)
        row.extend([pilot, rng.choice((0, depth)), size, draw(0.5, depth * 0.9)])
    else:
        row.append(size)
        if kind != "through":
            row.append(depth)
    return row


def compose(index, held=False, attempt=0):
    """Draw independent operations subject to the grammar, split and kernel feasibility.

    The number of cuts stays fixed across failed geometry attempts. Otherwise rejection
    sampling silently over-represents unmachined stock. Held streams condition on
    exactly one exclusion and randomize the position of its required operation.
    """
    group = index % len(HOLDOUTS) if held else None
    pair = HELD[group] if held and group < len(HELD) else None
    rng = random.Random(f"program:v2:{held}:{index}")
    count = rng.choices(range(5), weights=(12, 30, 26, 18, 14))[0]
    if held:
        count = 3 if group == 3 else max(count, 1)
    rng = random.Random(f"program:v2:{held}:{index}:{attempt}")
    draw = rng.uniform
    while True:
        stock = pair[0] if pair else rng.choice(program.STOCK)
        width, height = draw(54, 112), draw(20, 64)
        length = draw(54, 104) if stock == "box" else width
        if stock == "box":
            ops = [[stock, width, length, height]]
        elif stock == "cylinder":
            ops = [[stock, width, height]]
        elif stock == "polygon":
            ops = [[stock, rng.randint(5, 9), width, height]]
        else:
            ops = [[stock, width, height, width * draw(0.4, 0.75), height * draw(0.25, 0.65)]]
        if stock != "revolve" and rng.random() < 0.24:
            ops.append(["draft", draw(1, 5)])
        for face in ("top", "bottom"):
            if rng.random() < 0.22:
                ops.append([rng.choice(program.EDGES), face, draw(1, 4)])
        eligible = [kind for kind in program.CUTS if (stock, kind) not in HELD]
        kinds = rng.choices(eligible, k=count)
        required = rng.randrange(count) if count else None
        if pair:
            kinds[required] = pair[1]
        if group == 3:
            kinds = rng.sample(eligible, 3)
        for i, kind in enumerate(kinds):
            face = rng.choices(program.FACES, weights=(45, 15, 10, 10, 10, 10))[0]
            if face in ("top", "bottom"):
                spans = width, length, height
            elif face in ("right", "left"):
                spans = length, height, width
            else:
                spans = width, height, length
            repeat = None
            if group == 4 and i == required:
                repeat = ["circular", 5]
            elif rng.random() < 0.22:
                repeat = (
                    ["linear", rng.randint(2, 5)]
                    if rng.random() < 0.5
                    else ["circular", rng.choice((3, 4, 6, 7, 8))]
                )
            ops.append(_cut(rng, kind, face, spans, repeat))
            if repeat:
                ops.append(repeat)
        if rng.random() < 0.2:
            ops.append(["yaw", draw(-15, 15)])
        ops.append(["move", *(draw(-30, 30) for _ in range(3))])
        if holdouts(ops) != ((HOLDOUTS[group],) if held else ()):
            continue
        return program.validate(ops)


def sample(index, held=False):
    with TemporaryDirectory() as temp:
        return _sample(index, held, Path(temp))[0:2]


def _sample(index, held, temp):
    for attempt in range(MAX_ATTEMPTS):
        recipe = compose(index, held, attempt)
        path = temp / "sample.step"
        try:
            shape = program.build(recipe)
            program.reopen(shape, path)
            return recipe, program.tessellate(shape), attempt
        except Exception:
            if attempt == MAX_ATTEMPTS - 1:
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
            side = plane.shape[1]
            dist = (hits // side - center // side) ** 2 + (hits % side - center % side) ** 2
            plane.flat[hits[np.argpartition(dist, patch)[:patch]]] = False
        plane.flat[rng.choice(np.flatnonzero(plane), count - patch, replace=False)] = False


def capture(triangles, seed, noise=None, resolution=64):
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
        depth, mask, pitch = depth_views(sign * (tri - center), frame, resolution)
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
                        **capture(triangles, i, resolution=128),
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
    cuts, edges, repeats, pattern_counts = (Counter() for _ in range(4))
    retries = 0
    legacy = 0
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
                    0 <= rejected[i] < MAX_ATTEMPTS
                    and code == compose(start + i, False, int(rejected[i])),
                    "changed composition",
                )
                require(
                    not holdouts(code),
                    "held composition in training",
                )
                validate_observation({key: rows[i] for key, rows in views.items()})
                legacy += legacy_envelope(code)
                require(views["mask"][i].shape == (3, 128, 128), "expected 128 training grid")
                operations.update(row[0] for row in code)
                cuts[sum(row[0] in program.CUTS for row in code)] += 1
                edges[sum(row[0] in program.EDGES for row in code)] += 1
                patterns = [row for row in code if row[0] in program.PATTERNS]
                repeats[len(patterns)] += 1
                pattern_counts.update(f"{row[0]}-{row[1]}" for row in patterns)
                signature = json.dumps([row for row in code if row[0] not in ("move", "yaw")])
                digest = hashlib.sha256(signature.encode()).digest()
                require(digest not in seen, "duplicate program modulo placement")
                seen.add(digest)
            start += entry["count"]
    require(start == count, "unexpected release size")
    require(100 * legacy <= 15 * count, "legacy family cap exceeded")
    return dict(
        valid=start,
        rejected=retries,
        operations=dict(operations),
        cuts_per_design=dict(cuts),
        edges_per_design=dict(edges),
        patterns_per_design=dict(repeats),
        pattern_counts=dict(pattern_counts),
        legacy_upper_bound=legacy,
        held_pair_leaks=0,
        held_composition_leaks=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=24000)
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
