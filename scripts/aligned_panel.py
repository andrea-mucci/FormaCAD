"""Generate and seal the Gen-59 paired scans. Keep the seal on the local host."""

import argparse
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np
from scipy import ndimage

from formacad.data import camera, programs, readable
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts import check_readability as common, detail_panel as old

KINDS = ("keyway", "T-slot", "cross", "ellipse", "tilted", "taper", "V-groove", "opposed")
SHIFTS = ("ordinary", "correlated", "patch", "rounded")
START = dict(
    test=50000000,
    held=50100000,
    extra=50200000,
    novel=50300000,
    scope=50400000,
    dev=53000000,
    train=53100000,
    **dict.fromkeys(SHIFTS, 55000000),
)
SIZE = dict(
    test=2000,
    held=320,
    extra=264,
    novel=264,
    scope=160,
    dev=1000,
    train=1000,
    **dict.fromkeys(SHIFTS, 500),
)
GROUPS = dict(dev=("dev", "train"), test=("test", "held", "extra", "novel", "scope"), shift=SHIFTS)


def scope(i, domain=START["scope"]):
    rng = np.random.default_rng([domain, i])
    w, length, h = rng.uniform([72, 64, 26], [96, 88, 40])
    r = rng.uniform(7, 11)
    z = h / 2

    def xy(bottom):
        return cq.Workplane("XY", origin=(0, 0, bottom))

    box = xy(-z).box(w, length, h, centered=(True, True, False))
    kind = KINDS[i // 20]
    if kind == "keyway":
        tool = (
            xy(-h).circle(r).extrude(2 * h).union(xy(-h).center(r, 0).rect(r, r / 2).extrude(2 * h))
        )
    elif kind == "T-slot":
        tool = xy(z - 12).rect(w + 2, 2 * r).extrude(6).union(xy(z - 8).rect(w + 2, r).extrude(10))
    elif kind == "cross":
        tool = xy(z - 8).rect(4 * r, r).extrude(10).union(xy(z - 8).rect(r, 4 * r).extrude(10))
    elif kind == "ellipse":
        tool = xy(-h).ellipse(1.5 * r, r).extrude(2 * h)
    elif kind == "tilted":
        tool = xy(-h).circle(r).extrude(2 * h).rotate((0, 0, 0), (0, 1, 0), 20)
    elif kind == "taper":
        tool = xy(-z - 1).circle(r).extrude(h + 2, taper=-7)
    elif kind == "V-groove":
        tool = (
            cq.Workplane("YZ", origin=(-w, 0, 0))
            .polyline([(-r, z + 1), (r, z + 1), (0, z - r)])
            .close()
            .extrude(2 * w)
        )
    else:
        tool = (
            xy(-z - 1)
            .circle(r)
            .extrude(0.38 * h + 1)
            .union(xy(z + 1).circle(r * 0.8).extrude(-0.38 * h - 1))
        )
    shape = box.cut(tool).val().translate(tuple(rng.uniform(-25, 25, 3)))
    require(
        shape.isValid() and len(shape.Solids()) == 1 and 0 < shape.Volume() < w * length * h,
        "invalid scope",
    )
    return program.tessellate(shape)


def shift(clean, seed, kind):
    """Paired dropout and pose. Rounding approximates a quarter-circle edge at pixel centres."""
    obs = readable.noisy(clean, seed)
    if kind == "ordinary":
        return obs
    require(kind in SHIFTS, "unknown shift")
    rng = np.random.default_rng([59, 7, *seed])
    sigma = readable._rng(1, seed).uniform(0.05, 0.5)
    for prefix, sign in zip(camera.VIEWS, (1, -1), strict=True):
        for depth, mask, original, support in zip(
            obs[prefix + "depth_mm"],
            obs[prefix + "mask"],
            clean[prefix + "depth_mm"],
            clean[prefix + "mask"],
            strict=True,
        ):
            if kind == "correlated":
                field = ndimage.gaussian_filter(rng.normal(size=mask.shape), 2)
                noise = (field - field[mask].mean()) * sigma / field[mask].std()
                depth[mask] = original[mask] + noise[mask]
            elif kind == "patch":
                # A connected disk grown on the image, measured by lost valid rays.
                points = np.argwhere(mask)
                centre = points[rng.integers(len(points))]
                n = round(len(points) * rng.uniform(0.051, 0.149))
                order = np.argsort(np.sum((points - centre) ** 2, axis=1), kind="stable")
                mask[tuple(points[order[:n]].T)] = False
                depth[~mask] = 0
            else:
                # Integrate the circular roll-off across the boundary pixel. A
                # centre-only sample would often miss a subpixel 0.3 mm radius.
                radius = 0.3
                pitch = float(obs["pitch_mm"])
                edge = support & ~ndimage.binary_erosion(support)
                x = (np.arange(64) + 0.5) * pitch / 64
                drop = radius - np.sqrt(radius**2 - np.maximum(radius - x, 0) ** 2)
                depth[mask & edge] -= sign * drop.mean()
    return obs


def generate(panel, i):
    index = START[panel] + i
    truth = None
    group = ""
    if panel == "extra":
        tri = common.extra(i, domain=START[panel])
        group, count = common.A6[i // 24], common.A6_COUNTS[i // 24]
    elif panel == "novel":
        tri = old.novel(i, domain=START[panel])
        group, count = old.NOVEL[i // 24], old.COUNTS[i // 24]
    elif panel == "scope":
        tri = scope(i)
        group, count = KINDS[i // 20], (2, 2, 2, 1, 1, 1, 1, 2)[i // 20]
    else:
        held = panel == "held"
        truth, tri = readable.sample(i if panel == "train" else index, held=held)
        group = programs.HOLDOUTS[index % 5] if held else ""
        require(programs.holdouts(truth) == ((group,) if held else ()), "split mismatch")
        count = sum(row[0] in program.CUTS for row in truth)
    seed = [59, index]
    label, target, clean = scan_frame.capture(truth, tri, seed)
    obs = (
        shift(clean, seed, panel)
        if panel in SHIFTS
        else readable.noisy(clean, seed, noise=None if truth else 0.1)
    )
    meta = dict(
        panel=panel,
        group=group,
        cuts=count,
        truth=label,
        signature=common.signature(truth).hex() if truth else None,
        camera=camera.camera_digest(obs),
    )
    return dict(metadata=json.dumps(meta, allow_nan=False), target=target, **obs)


def plan(split):
    for panel in GROUPS[split]:
        for i in range(SIZE[panel]):
            yield panel, i


def prepare(job):
    folder, p, i = job
    name = old.key(p, i)
    path = folder / (name + ".npz")
    if not path.exists():
        common.cool()
        data = deadline.bounded(180, generate, p, i)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **data)
        tmp.replace(path)
    return name, common.digest(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=GROUPS)
    parser.add_argument("--temporary", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    folder = args.root / "panel"
    common.folder(folder)
    rows = dict(
        common.pooled(
            prepare, ((folder, p, i) for p, i in plan(args.split)), args.workers, common.warm
        )
    )
    if not args.temporary:
        common.freeze(args.root / (args.split + ".json"), rows)
    print(old.binding(rows))
