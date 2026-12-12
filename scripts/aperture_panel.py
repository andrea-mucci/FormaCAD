"""Generate private Gen-61 captures. Only development may run on a temporary worker."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import camera, programs, readable
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts import aligned_panel, check_readability as common, detail_panel, robust_panel

SCOPE = ("extra", "novel", "scope", "new", "mouth")
SHIFT = (*robust_panel.SHIFTS, "eroded", "bias", "tilt", "noise08")
DEV_SCOPE = tuple("dev_" + panel for panel in SCOPE)
START = {
    "test": 90_000_000,
    "held": 90_100_000,
    "train": 94_000_000,
    "dev": 93_000_000,
    **{panel: 90_200_000 + i * 100_000 for i, panel in enumerate(SCOPE)},
    **{panel: 93_100_000 + i * 100_000 for i, panel in enumerate(DEV_SCOPE)},
    **dict.fromkeys(SHIFT, 95_000_000),
}
SIZE = {
    **{p: robust_panel.SIZE[p] for p in ("test", "held", "train", "dev", *SCOPE[:-1])},
    "mouth": 160,
    **dict.fromkeys(SHIFT, 500),
}
SIZE.update({dev: SIZE[panel] for dev, panel in zip(DEV_SCOPE, SCOPE, strict=True)})
GROUPS = {
    "dev": ("dev",),
    "devscope": DEV_SCOPE,
    "train": ("train",),
    "test": ("test", "held", *SCOPE),
    "shift": SHIFT,
}


def mesh(panel, i, domain):
    if panel == "extra":
        kind = common.A6[i // 24]
        tri = (
            robust_panel.drafted_box(i, domain=domain)
            if kind == "draft-12"
            else common.extra(i, domain=domain)
        )
        return tri, kind, common.A6_COUNTS[i // 24]
    if panel == "novel":
        return (
            detail_panel.novel(i, domain=domain),
            detail_panel.NOVEL[i // 24],
            detail_panel.COUNTS[i // 24],
        )
    if panel == "scope":
        return (
            aligned_panel.scope(i, domain),
            aligned_panel.KINDS[i // 20],
            (2, 2, 2, 1, 1, 1, 1, 2)[i // 20],
        )
    if panel == "new":
        return (
            robust_panel.novel(i, domain=domain),
            robust_panel.NEW[i // 20],
            (1, 1, 1, 1, 0, 0, 0, 1)[i // 20],
        )
    from scripts import scope_geometry

    return scope_geometry.novel(i, domain), scope_geometry.FAMILIES[i // 20], 1


def generate(panel, i):
    require(panel in START and 0 <= i < SIZE[panel], "unknown capture")
    index = START[panel] + i
    seed = [61, index]
    scope = panel.removeprefix("dev_")
    truth, group = None, ""
    if scope in SCOPE:
        tri, group, count = mesh(scope, i, START[panel])
    else:
        held = panel == "held"
        truth, tri = readable.sample(i if panel == "train" else index, held=held)
        group = programs.HOLDOUTS[index % 5] if held else ""
        require(programs.holdouts(truth) == ((group,) if held else ()), "unexpected group")
        count = sum(row[0] in program.CUTS for row in truth)
    if panel in SHIFT[6:]:
        from scripts import scope_geometry

        label, target, obs = scope_geometry.shifted(truth, tri, seed, panel)
    else:
        label, target, clean = scan_frame.capture(truth, tri, seed)
        obs = (
            robust_panel.shift(clean, seed, panel)
            if panel in SHIFT
            else readable.noisy(clean, seed, noise=None if truth else 0.1)
        )
    return capture_record(panel, seed, truth, group, count, label, target, obs)


def capture_record(panel, seed, truth, group, count, label, target, obs):
    rng = readable._rng(1, seed)
    sigma = float(rng.uniform(0.05, 0.5)) if truth else 0.1
    meta = dict(
        panel=panel,
        group=group,
        cuts=count,
        truth=label,
        signature=common.signature(truth).hex() if truth else None,
        camera=camera.camera_digest(obs),
        noise_mm=0.8 if panel == "noise08" else sigma,
        dropout=float(rng.uniform(0.02, 0.15)),
    )
    return dict(metadata=json.dumps(meta, allow_nan=False), target=target, **obs)


def shift_captures(i, panels=SHIFT):
    """Build the stock once and reuse the ordinary pose for every same-pose condition."""
    from scripts import scope_geometry

    require(0 <= i < SIZE["ordinary"] and set(panels) <= set(SHIFT), "invalid paired shift request")
    index = START["ordinary"] + i
    seed = [61, index]
    truth, tri = readable.sample(index)
    require(not programs.holdouts(truth), "unexpected held shift design")
    count = sum(row[0] in program.CUTS for row in truth)
    ordinary = scan_frame.capture(truth, tri, seed) if any(p != "tilt" for p in panels) else None
    for p in panels:
        require(START[p] + i == index, "shift design mismatch")
        if p == "tilt":
            label, target, obs = scope_geometry.shifted(truth, tri, seed, p)
        else:
            label, target, clean = ordinary
            obs = (
                scope_geometry.perturb(clean, seed, p)
                if p in scope_geometry.SHIFTS
                else robust_panel.shift(clean, seed, p)
            )
        yield p, capture_record(p, seed, truth, "", count, label, target, obs)


def write_capture(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    with tmp.open("xb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path)


def _write_shifts(folder, i, missing):
    for p, data in shift_captures(i, missing):
        write_capture(folder / (detail_panel.key(p, i) + ".npz"), data)


def prepare_shifts(job):
    folder, i = job
    paths = {p: folder / (detail_panel.key(p, i) + ".npz") for p in SHIFT}
    missing = tuple(p for p, path in paths.items() if not path.exists())
    if missing:
        common.cool()
        # The isolated child writes each file atomically and returns no mesh through IPC.
        # A retry builds only the conditions still missing after an interruption.
        deadline.bounded(180, _write_shifts, folder, i, missing)
    return {path.stem: common.digest(path) for path in paths.values()}


def prepare(job):
    folder, panel, i = job
    name = detail_panel.key(panel, i)
    path = folder / (name + ".npz")
    if not path.exists():
        common.cool()
        data = deadline.bounded(180, generate, panel, i)
        write_capture(path, data)
    return name, common.digest(path)


def plan(split):
    for panel in GROUPS[split]:
        for i in range(SIZE[panel]):
            yield panel, i


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=GROUPS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--temporary", action="store_true")
    args = parser.parse_args()
    require(
        not args.temporary or args.split == "dev", "worker is restricted to ordinary development"
    )
    os.umask(0o077)
    folder = args.root / "panel"
    common.folder(folder)
    if args.split == "shift":
        batches = common.pooled(
            prepare_shifts,
            ((folder, i) for i in range(SIZE["ordinary"])),
            args.workers,
            common.warm,
        )
        scans = {name: sha for batch in batches for name, sha in batch.items()}
        names = (detail_panel.key(p, i) for p, i in plan("shift"))
        rows = {name: scans[name] for name in names}
    else:
        jobs = ((folder, p, i) for p, i in plan(args.split))
        rows = dict(common.pooled(prepare, jobs, args.workers, common.warm))
    if not args.temporary:
        common.freeze(args.root / (args.split + ".json"), rows)
    print(len(rows), detail_panel.binding(rows), flush=True)


if __name__ == "__main__":
    main()
