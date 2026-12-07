"""Confirmation-only paired rays with irregular missing regions and moving retakes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.data import compound_examples, opposing, recapture, visibility
from formacad.data.axial_examples import digest
from formacad.data.mesh_io import depth_views
from formacad.data.private_io import private_output, read_unique
from formacad.eval import layout_transfer, repeat_motion
from formacad.eval.bench_v1 import sensor
from formacad.kernel import compound_stock
from formacad.kernel.axial_program import require
from formacad.kernel.section_loft import tessellate

COUNT = 192
START = 4910000
VERSION = "irregular-repeat-v1"
CONDITIONS = ("clear", "persistent", "motion", "both")
PANEL = "6930a14071187d2c6f0f5e3a9cb8805859c37a859f59984308b60e61bf8b939a"


def recipe(index):
    require(type(index) is int and 0 <= index < COUNT, "invalid confirmation index")
    key = START + index
    target = compound_examples.draw(key, index)
    target["length"] = target["width"]
    angle = np.random.default_rng([49, key]).uniform(-np.pi, np.pi)
    rotation = Rotation.from_euler("z", angle).as_matrix()[:2, :2]
    for group in target["groups"].values():
        group["offsets"] = (np.asarray(group["offsets"]) @ rotation.T).tolist()
    return compound_stock.validate(target)


def outages(index):
    """Two masks determined without consulting geometry, poses, depth or labels."""
    rng = np.random.default_rng([491, START + index])
    row, col = np.indices((64, 64))
    x, y = rng.integers(19, 45, size=2)
    patch = ((row - y) ** 2 + (col - x) ** 2 <= 10**2) | (
        (row - y + 6) ** 2 + (col - x - 7) ** 2 <= 7**2
    )
    band = abs(col - rng.integers(15, 49) - 3 * np.sin(row / 6)) <= rng.integers(5, 9)
    if rng.integers(2):
        band = band.T
    empty = np.zeros_like(patch)
    masks = ((empty, empty), (patch, empty), (band, empty), (patch, band))[index // 4 % 4]
    return np.stack(masks[::-1] if index // 16 % 2 else masks)


def panel():
    identity = compound_examples.identity
    seen = {
        identity(source.recipe(split, i))
        for source in (compound_examples, visibility, recapture)
        for split, n in source.COUNTS.items()
        for i in range(n)
    }
    seen.update(identity(compound_stock.example(i)) for i in range(72))
    seen.update(identity(pair[0]) for pair in layout_transfer.panel())
    seen.update(map(identity, repeat_motion.panel()))
    fingerprint = hashlib.sha256(json.dumps([VERSION, START, COUNT, CONDITIONS]).encode())
    for i in range(COUNT):
        target = recipe(i)
        key = identity(target)
        require(key not in seen, "overlapping profile")
        seen.add(key)
        fingerprint.update(json.dumps(target, sort_keys=True).encode())
        fingerprint.update(outages(i).tobytes())
    return fingerprint.hexdigest()


def move(points, key):
    rng = np.random.default_rng([492, key])
    direction = rng.uniform(-np.pi, np.pi)
    moved = points @ Rotation.from_euler("z", rng.choice([-2, 2]), degrees=True).as_matrix().T
    moved += 2 * np.array([np.cos(direction), np.sin(direction), 0])
    return moved


def capture(index):
    key = START + index
    target = recipe(index)
    triangles = tessellate(compound_stock.build(target))
    _, views = opposing.capture_triangles(triangles, key)
    initial = {k: views[k] for k in opposing.CAMERA_FIELDS}
    rotation, shift = sensor.pose(np.random.default_rng([450, key]))
    local = triangles @ rotation.T + shift - initial["center_mm"]
    frame = dict(center_mm=np.zeros(3), extent_mm=[62 * float(initial["pitch_mm"])] * 3)
    moved = move(local, key)
    repeats = {}
    for side, prefix in enumerate(recapture.VIEWS):
        missing = outages(index)[side]
        for field in ("depth_mm", "mask"):
            initial[prefix + field][2, missing] = 0
        for motion, points in enumerate((local, moved)):
            depth, valid, pitch = depth_views(-points if side else points, frame)
            require(np.isclose(pitch, initial["pitch_mm"]), "changed pitch")
            if side:
                depth, valid = -depth[:, ::-1, ::-1], valid[:, ::-1, ::-1]
            depth, valid = sensor.disturb_rays(
                depth[2:], valid[2:], np.random.default_rng([493, key, side])
            )
            repeats[f"d{motion}{side}"] = depth[0]
            repeats[f"m{motion}{side}"] = valid[0]
    opposing.validate_observation(initial)
    return dict(program=json.dumps(target, sort_keys=True), **initial, **repeats)


def write(job):
    root, index = job
    path = root / f"{index}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, **capture(index))
    return digest(path)


def load(root, index):
    target = recipe(index)
    with np.load(root / f"{index}.npz", allow_pickle=False) as row:
        expected = {f"{k}{m}{s}" for k in "dm" for m in range(2) for s in range(2)}
        require(
            set(row.files) == {"program", *opposing.CAMERA_FIELDS, *expected}
            and json.loads(row["program"].item()) == target,
            "changed record",
        )
        initial = {key: row[key] for key in opposing.CAMERA_FIELDS}
        alternatives = {}
        for arm in CONDITIONS:
            motion = int(arm in ("motion", "both"))
            alternatives[arm] = [initial]
            for side, prefix in enumerate(recapture.VIEWS):
                depth, mask = row[f"d{motion}{side}"], row[f"m{motion}{side}"]
                if arm in ("persistent", "both"):
                    missing = outages(index)[side]
                    depth[missing], mask[missing] = 0, False
                alternatives[arm].append(recapture.replace_view(initial, prefix, depth, mask))
    return target, alternatives


def verify(root):
    manifest = root / "manifest.json"
    require(digest(manifest) == (root / "manifest.sha256").read_text().strip(), "changed manifest")
    info = read_unique(manifest)
    require(
        info["panel"] == PANEL == panel()
        and info["role"] == "evaluation_only"
        and len(info["files"]) == COUNT
        and set(root.iterdir())
        == {manifest, root / "manifest.sha256", *(root / f"{i}.npz" for i in range(COUNT))},
        "changed panel",
    )
    seen = set()
    for i, value in enumerate(info["files"]):
        require(digest(root / f"{i}.npz") == value, "changed capture")
        _, arms = load(root, i)
        keys = {opposing.camera_digest(obs) for views in arms.values() for obs in views}
        require(not keys.intersection(seen), "capture reused across designs")
        seen.update(keys)
    return digest(manifest)


def create(root, workers):
    require(1 <= workers <= 8 and panel() == PANEL, "invalid settings or panel")
    private_output(root)
    with ProcessPoolExecutor(workers) as pool:
        files = list(pool.map(write, [(root, i) for i in range(COUNT)]))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(dict(panel=PANEL, role="evaluation_only", files=files)))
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
    print(json.dumps(dict(evaluation_only=COUNT)))
