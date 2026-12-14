"""Private Gen-62 panel. Development diagnostics reuse the first 100 dev solids."""

import argparse
import os
from pathlib import Path

from formacad.data import programs, readable
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts import aperture_panel as previous, check_readability as common, detail_panel
from scripts import robust_panel, scope_geometry

SCOPE = (*previous.SCOPE, "near")
SHIFT = ("ordinary", "correlated", "patch", "misregistration", "eroded", "tilt")
DIAGNOSTIC = ("dev_spikes", "dev_bias", "dev_correlated")
DEV_SCOPE = tuple("dev_" + p for p in SCOPE)
START = dict(test=110_000_000, held=110_100_000, train=114_000_000, dev=113_000_000)
START.update({name: 110_200_000 + i * 100_000 for i, name in enumerate(SCOPE)})
START.update({name: 113_100_000 + i * 100_000 for i, name in enumerate(DEV_SCOPE)})
START.update(dict.fromkeys(SHIFT, 115_000_000))
START.update(dict.fromkeys(DIAGNOSTIC, START["dev"]))
SIZE = {p: previous.SIZE[p] for p in ("test", "held", "train", "dev", *previous.SCOPE)}
SIZE["near"] = 120
SIZE.update({dev: SIZE[p] for dev, p in zip(DEV_SCOPE, SCOPE, strict=True)})
SIZE.update(dict.fromkeys(SHIFT, 300))
SIZE.update(dict.fromkeys(DIAGNOSTIC, 100))
GROUPS = dict(
    dev=("dev",),
    devscope=DEV_SCOPE,
    diagnosis=DIAGNOSTIC,
    test=("test", "held", *SCOPE),
    train=("train",),
    shift=SHIFT,
)


def plan(split):
    for name in GROUPS[split]:
        for i in range(SIZE[name]):
            yield name, i


def mesh(name, i, domain):
    if name == "near":
        from formacad.data import unsupported_shapes

        return unsupported_shapes.near(i, domain), unsupported_shapes.NEAR[i // 20], 1
    return previous.mesh(name, i, domain)


def generate(panel, i):
    require(panel in START and 0 <= i < SIZE[panel], "unknown capture")
    index = START[panel] + i
    seed = [62, index]
    kind = panel.removeprefix("dev_")
    truth, group = None, ""
    if kind in SCOPE:
        tri, group, count = mesh(kind, i, START[panel])
    else:
        held = panel == "held"
        truth, tri = readable.sample(i if panel == "train" else index, held=held)
        group = programs.HOLDOUTS[index % 5] if held else ""
        require(programs.holdouts(truth) == ((group,) if held else ()), "unexpected group")
        count = sum(row[0] in program.CUTS for row in truth)
    if kind in scope_geometry.SHIFTS:
        label, target, obs = scope_geometry.shifted(truth, tri, seed, kind)
    else:
        label, target, clean = scan_frame.capture(truth, tri, seed)
        if kind in robust_panel.SHIFTS:
            obs = robust_panel.shift(clean, seed, kind)
        else:
            obs = readable.noisy(clean, seed, noise=None if truth else 0.1)
    return previous.capture_record(panel, seed, truth, group, count, label, target, obs)


def prepare(job):
    folder, panel, i = job
    name = detail_panel.key(panel, i)
    path = folder / (name + ".npz")
    if not path.exists():
        common.cool()
        previous.write_capture(path, deadline.bounded(180, generate, panel, i))
    return name, common.digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=GROUPS)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    folder = args.root / "panel"
    common.folder(folder)
    jobs = ((folder, p, i) for p, i in plan(args.split))
    rows = dict(common.pooled(prepare, jobs, args.workers, common.warm))
    common.freeze(args.root / (args.split + ".json"), rows)
    print(len(rows), detail_panel.binding(rows), flush=True)


if __name__ == "__main__":
    main()
