"""Freeze fresh designs with two separately sampled axial retakes in a shared frame."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import compound_examples, opposing, visibility
from formacad.data.axial_examples import digest
from formacad.data.mesh_io import depth_views
from formacad.data.private_io import private_output, read_unique
from formacad.eval.bench_v1 import sensor
from formacad.kernel import compound_stock
from formacad.kernel.axial_program import require
from formacad.kernel.section_loft import tessellate

COUNTS = dict(train=576, validation=128, test=192)
VERSION = "repeat-axial-v1"
PANEL = "d116c0797b3d4601ad47f414a7f2ae0640096c04a9f4f5f5cdecac0a4eefda76"
VIEWS = ("", "negative_")


def seed(split, index):
    require(split in COUNTS and type(index) is int and 0 <= index < COUNTS[split], "invalid index")
    return (481 + list(COUNTS).index(split)) * 10000 + index


def recipe(split, index):
    key = seed(split, index)
    program = compound_examples.draw(key, index)
    program["length"] = program["width"]
    angle = np.random.default_rng([48, key]).uniform(-np.pi, np.pi)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for group in program["groups"].values():
        group["offsets"] = (np.asarray(group["offsets"]) @ rotation.T).tolist()
    return compound_stock.validate(program)


def panel():
    from formacad.eval import layout_transfer

    identity = compound_examples.identity
    seen = {identity(compound_stock.example(i)) for i in range(72)}
    seen.update(identity(pair[0]) for pair in layout_transfer.panel())
    for prior in (compound_examples, visibility):
        seen.update(
            identity(prior.recipe(split, i)) for split, n in prior.COUNTS.items() for i in range(n)
        )
    programs = []
    for split, count in COUNTS.items():
        for i in range(count):
            target = recipe(split, i)
            key = identity(target)
            require(key not in seen, "overlapping profile")
            seen.add(key)
            programs.append(target)
    return hashlib.sha256(
        json.dumps([VERSION, COUNTS, programs], sort_keys=True).encode()
    ).hexdigest()


def acquire(tri, key):
    rng = np.random.default_rng([481, key])
    rotation, shift = sensor.pose(rng)
    world = tri @ rotation.T + shift
    lo, hi = world.min((0, 1)), world.max((0, 1))
    center = 5 * np.round((lo + hi) / 10)
    extent = 5 * np.ceil((np.max(hi - lo) + 8) / 5)
    frame = dict(center_mm=np.zeros(3), extent_mm=[extent] * 3)
    obs = dict(center_mm=center)
    repeats = {}
    for prefix in VIEWS:
        depth, mask, pitch = depth_views((-1 if prefix else 1) * (world - center), frame)
        if prefix:
            depth, mask = -depth[:, ::-1, ::-1], mask[:, ::-1, ::-1]
        obs["pitch_mm"] = np.asarray(pitch)
        obs[prefix + "depth_mm"], obs[prefix + "mask"] = sensor.disturb_rays(depth, mask, rng)
        fresh, valid = sensor.disturb_rays(depth[2:], mask[2:], rng)
        repeats[prefix + "depth_mm"], repeats[prefix + "mask"] = fresh[0], valid[0]
    # Balance intact, narrow, medium and wide bands across stock and cut count.
    width = (0, 4, 8, 12)[key // 4 % 4]
    prefix = VIEWS[rng.integers(2)]
    start = rng.integers(10, 55 - width)
    stripe = np.indices((64, 64))[rng.integers(2)]
    missing = (stripe >= start) & (stripe < start + width)
    for field in ("depth_mm", "mask"):
        obs[prefix + field][2, missing] = 0
    opposing.validate_observation(obs)
    return obs, repeats


def replace_view(obs, prefix, depth, mask):
    """Replace one image in the same registered camera frame. No hidden-band metadata."""
    require(
        prefix in VIEWS
        and np.shape(depth) == np.shape(mask) == (64, 64)
        and np.asarray(mask).dtype.kind == "b"
        and np.asarray(depth).dtype.kind in "iuf",
        "invalid repeat",
    )
    opposing.validate_observation(obs)
    result = {field: np.array(obs[field], copy=True) for field in compound_examples.FIELDS}
    result[prefix + "depth_mm"][2] = depth
    result[prefix + "mask"][2] = mask
    opposing.validate_observation(result)
    return result


def write(job):
    root, split, index = job
    target = recipe(split, index)
    obs, repeats = acquire(tessellate(compound_stock.build(target)), seed(split, index))
    path = root / split / f"{index}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            program=json.dumps(target, sort_keys=True, allow_nan=False),
            **obs,
            **{"repeat_" + k: v for k, v in repeats.items()},
        )
    return digest(path)


def load(root, split, index):
    target = recipe(split, index)
    repeat_fields = [prefix + field for prefix in VIEWS for field in ("depth_mm", "mask")]
    with np.load(root / split / f"{index}.npz", allow_pickle=False) as row:
        require(
            set(row.files)
            == {"program", *compound_examples.FIELDS, *("repeat_" + k for k in repeat_fields)}
            and json.loads(row["program"].item()) == target,
            "changed record",
        )
        obs = {field: row[field] for field in compound_examples.FIELDS}
        repeats = {field: row["repeat_" + field] for field in repeat_fields}
    alternatives = [
        replace_view(obs, prefix, repeats[prefix + "depth_mm"], repeats[prefix + "mask"])
        for prefix in VIEWS
    ]
    return target, [obs, *alternatives]


def verify(root):
    manifest = root / "manifest.json"
    require(digest(manifest) == (root / "manifest.sha256").read_text().strip(), "changed manifest")
    info = read_unique(manifest)
    require(
        info["version"] == VERSION
        and info["private"] is True
        and info["panel"] == PANEL == panel()
        and set(info["files"]) == set(COUNTS),
        "changed panel",
    )
    seen = set()
    for split, count in COUNTS.items():
        hashes = info["files"][split]
        require(
            len(hashes) == count
            and set((root / split).iterdir()) == {root / split / f"{i}.npz" for i in range(count)},
            "incomplete split",
        )
        for i, expected in enumerate(hashes):
            require(digest(root / split / f"{i}.npz") == expected, "changed capture")
            for obs in load(root, split, i)[1]:
                key = hashlib.sha256(
                    b"".join(obs[field].tobytes() for field in compound_examples.FIELDS)
                ).digest()
                require(key not in seen, "duplicate observation")
                seen.add(key)
    return digest(manifest)


def create(root, workers):
    require(1 <= workers <= 8 and panel() == PANEL, "invalid settings or panel")
    private_output(root)
    files = {}
    with ProcessPoolExecutor(workers) as pool:
        for split, count in COUNTS.items():
            (root / split).mkdir(mode=0o700)
            files[split] = list(
                pool.map(write, [(root, split, i) for i in range(count)], chunksize=4)
            )
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(dict(private=True, version=VERSION, panel=PANEL, files=files), sort_keys=True)
    )
    (root / "manifest.sha256").write_text(digest(manifest) + "\n")
    verify(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        create(args.root, args.workers)
    except Exception:
        raise SystemExit(
            "Release failed. Check dependencies and fresh private destination."
        ) from None
    print(json.dumps(COUNTS))
