"""Private paired captures with a missing band in one axial view."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import compound_examples, opposing
from formacad.data.axial_examples import digest
from formacad.data.private_io import private_output, read_unique
from formacad.kernel import compound_stock
from formacad.kernel.axial_program import require
from formacad.kernel.section_loft import tessellate

COUNTS = dict(train=512, validation=96, test=192)
STREAM = dict(train=471, validation=472, test=473)
VERSION = "rotated-band-v1"
ARMS = ("paired", "partial")
PANEL = "39cd133d8e17d460dcc283fb07a68f04b88b9fbc25920c38a328da6176654243"


def seed(split, index):
    require(split in COUNTS and type(index) is int and 0 <= index < COUNTS[split], "invalid index")
    return STREAM[split] * 10000 + index


def recipe(split, index):
    key = seed(split, index)
    program = compound_examples.draw(key, index)
    program["length"] = program["width"]
    angle = np.random.default_rng([47, key]).uniform(-np.pi, np.pi)
    cosine, sine = np.cos(angle), np.sin(angle)
    for group in program["groups"].values():
        x, y = group["offsets"][0]
        group["offsets"] = [[float(cosine * x - sine * y), float(sine * x + cosine * y)]]
    return compound_stock.validate(program)


def partial(obs, key):
    """Delete an image-space strip independently of geometry. Reveal no hidden depths."""
    rng = np.random.default_rng([474, key])
    prefix = ("", "negative_")[rng.integers(2)]
    axis = rng.integers(2)
    start = rng.integers(12, 45)
    band = np.indices((64, 64))[axis]
    missing = (band >= start) & (band < start + 8)
    result = {field: np.array(obs[field], copy=True) for field in compound_examples.FIELDS}
    for field in ("mask", "depth_mm"):
        result[prefix + field][2, missing] = 0
    opposing.validate_observation(result)
    return result


def panel():
    from formacad.eval.layout_transfer import panel as previous_layouts

    identity = compound_examples.identity
    seen = {identity(compound_stock.example(i)) for i in range(72)}
    seen.update(identity(pair[0]) for pair in previous_layouts())
    seen.update(
        identity(compound_examples.recipe(split, i))
        for split, count in compound_examples.COUNTS.items()
        for i in range(count)
    )
    programs = []
    for split, count in COUNTS.items():
        for i in range(count):
            program = recipe(split, i)
            key = identity(program)
            require(key not in seen, "overlapping release")
            seen.add(key)
            programs.append(program)
    return hashlib.sha256(json.dumps(programs, sort_keys=True).encode()).hexdigest()


def write(job):
    root, split, index = job
    target = recipe(split, index)
    obs = opposing.capture_triangles(tessellate(compound_stock.build(target)), seed(split, index))[
        1
    ]
    path = root / split / f"{index}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            program=json.dumps(target, sort_keys=True, allow_nan=False),
            **{field: obs[field] for field in compound_examples.FIELDS},
        )
    return digest(path)


def load(root, split, index):
    expected = recipe(split, index)
    with np.load(root / split / f"{index}.npz", allow_pickle=False) as record:
        require(
            set(record.files) == {"program", *compound_examples.FIELDS}
            and json.loads(record["program"].item()) == expected,
            "changed record",
        )
        obs = {name: record[name] for name in compound_examples.FIELDS}
    opposing.validate_observation(obs)
    return expected, {"paired": obs, "partial": partial(obs, seed(split, index))}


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
            _, arms = load(root, split, i)
            for obs in arms.values():
                key = hashlib.sha256(
                    b"".join(obs[field].tobytes() for field in compound_examples.FIELDS)
                ).digest()
                require(key not in seen, "duplicate capture")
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
