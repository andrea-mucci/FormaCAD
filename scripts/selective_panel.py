"""Fresh local T1 benchmark with enriched coverage of two unsupported shapes."""

import argparse
import os
from pathlib import Path
import sys

from formacad.data import programs, readable
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts import (
    aperture_panel,
    check_readability as common,
    detail_panel,
    robust_panel,
    scope_geometry,
    select_aperture,
    specialist_panel,
)

SCOPE = ("mouth", "near")
SHIFT = ("ordinary", "correlated", "patch", "eroded", "tilt")
GROUPS = {"test": ("test", *SCOPE), "shift": SHIFT}
SIZE = {"test": 1000, "mouth": 360, "near": 120, **dict.fromkeys(SHIFT, 100)}
START = {
    "test": 150_000_000,
    "mouth": 150_100_000,
    "near": 150_200_000,
    **dict.fromkeys(SHIFT, 151_000_000),
}


def plan(split):
    for name in GROUPS[split]:
        for i in range(SIZE[name]):
            yield name, i


def seed(name, i):
    require(name in SIZE and 0 <= i < SIZE[name], "unknown capture")
    return [64, START[name] + i]


def scope_key(name, i):
    """Retain the balanced first 160 mouths. Add five independent blocks per hard kind."""
    seed(name, i)
    require(name in SCOPE, "unknown scope")
    if name == "mouth" and i >= 160:
        kind, j = divmod(i - 160, 100)
        return (1, 6)[kind] * 20 + j % 20, START[name] + 1 + j // 20
    return i, START[name]


def generate(names, i):
    key = seed(names[0], i)
    require(all(seed(name, i) == key for name in names), "mixed capture domains")
    group = ""
    if names[0] in SCOPE:
        tri, group, count = specialist_panel.mesh(names[0], *scope_key(names[0], i))
        truth = None
    else:
        truth, tri = readable.sample(key[1])
        require(not programs.holdouts(truth), "unexpected held-out program")
        count = sum(row[0] in program.CUTS for row in truth)
    if names[0] in SHIFT:
        yield from shifted(truth, tri, key, names, count)
    else:
        label, target, clean = scan_frame.capture(truth, tri, key)
        obs = readable.noisy(clean, key, noise=0.1 if truth is None else None)
        yield names[0], aperture_panel.capture_record(
            names[0], key, truth, group, count, label, target, obs
        )


def shifted(truth, tri, key, names, count):
    ordinary = scan_frame.capture(truth, tri, key)
    for name in names:
        if name == "tilt":
            label, posed, obs = scope_geometry.shifted(truth, tri, key, name)
        else:
            label, posed, clean = ordinary
            if name == "eroded":
                obs = scope_geometry.perturb(clean, key, name)
            else:
                obs = robust_panel.shift(clean, key, name)
        yield name, aperture_panel.capture_record(name, key, truth, "", count, label, posed, obs)


def prepare(job):
    folder, names, i = job
    paths = {name: folder / (detail_panel.key(name, i) + ".npz") for name in names}
    missing = tuple(k for k, path in paths.items() if not path.exists())
    if missing:
        common.cool()
        for name, record in deadline.bounded(180, lambda: list(generate(missing, i))):
            aperture_panel.write_capture(paths[name], record)
    return {path.stem: common.digest(path) for path in paths.values()}


def build(root, workers):
    require(workers > 0 and not (root / "selection.json").exists(), "invalid preparation")
    folder = root / "panel"
    common.folder(folder)
    common.freeze(root / "generator.json", {"source": common.digest(Path(__file__)), "size": SIZE})
    for split in GROUPS:
        jobs = ((folder, (name,), i) for name, i in plan(split))
        if split == "shift":
            jobs = ((folder, SHIFT, i) for i in range(SIZE["ordinary"]))
        hashes = {}
        for bundle in common.pooled(prepare, jobs, workers, common.warm):
            hashes.update(bundle)
        common.freeze(root / (split + ".json"), hashes)
    result = select_aperture.split_check(root, protocol=sys.modules[__name__])
    print("Checked captures", result["captures"], "distinct unsupported", result["scope_shapes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    build(args.root, args.workers)


if __name__ == "__main__":
    main()
