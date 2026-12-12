"""Gen-60 local paired capture panels."""

import argparse
import json
import os
from pathlib import Path
import numpy as np
from formacad.data import camera, programs, readable
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts import aligned_panel as prior, check_readability as common, detail_panel as old

SHIFTS = (*prior.SHIFTS, "spikes", "misregistration")
START = dict(
    test=70000000,
    held=70100000,
    extra=70200000,
    novel=70300000,
    scope=70400000,
    new=70500000,
    dev=73000000,
    train=73100000,
    dcorr=73000000,
    dpatch=73000000,
    **dict.fromkeys(SHIFTS, 75000000),
)
SIZE = dict(**prior.SIZE, new=160, dcorr=500, dpatch=500, spikes=500, misregistration=500)
GROUPS = dict(
    dev=("dev",),
    train=("train",),
    defects=("dcorr", "dpatch"),
    test=(*prior.GROUPS["test"], "new"),
    shift=SHIFTS,
)
NEW = ("ball", "three-diameter", "triangle", "arc", "rounded-box", "incline", "shaft", "dovetail")


def novel(i, *, domain=START["new"]):
    import cadquery as cq

    rng = np.random.default_rng([domain, i])
    w, length, h = rng.uniform([74, 68, 28], [96, 88, 40])
    xy = cq.Workplane("XY")
    stock = xy.box(w, length, h, centered=(True, True, False))
    top = xy.workplane(offset=h)
    kind = NEW[i // 20]
    if kind == "ball":
        r, depth = rng.uniform([5, 10], [8, 16])
        tool = (
            top.circle(r).extrude(-(depth - r)).union(xy.sphere(r).translate((0, 0, h - depth + r)))
        )
        result = stock.cut(tool)
    elif kind == "three-diameter":
        r = rng.uniform(5, 8)
        result = stock
        for radius, depth in [(r, h + 1), (1.6 * r, h * 0.65), (2.2 * r, h * 0.32)]:
            result = result.cut(top.circle(radius).extrude(-depth))
    elif kind == "triangle":
        result = stock.cut(top.polygon(3, rng.uniform(26, 34)).extrude(-rng.uniform(7, 14)))
    elif kind == "arc":
        r, width = rng.uniform([16, 7], [20, 9])
        a = np.deg2rad(55)

        def point(rad, angle):
            return (rad * np.cos(angle), rad * np.sin(angle))

        outer, inner = r + width / 2, r - width / 2
        path = (
            top.moveTo(*point(outer, -a))
            .threePointArc((outer, 0), point(outer, a))
            .lineTo(*point(inner, a))
            .threePointArc((inner, 0), point(inner, -a))
            .close()
        )
        result = stock.cut(path.extrude(-10))
        for angle in (-a, a):
            result = result.cut(top.center(*point(r, angle)).circle(width / 2).extrude(-10))
    elif kind == "rounded-box":
        result = stock.edges("|Z").fillet(rng.uniform(9, 14))
    elif kind == "incline":
        slope = np.tan(np.deg2rad(rng.uniform(8, 12)))
        result = stock.cut(
            cq.Workplane("XZ")
            .polyline(
                [(-w, h - 1.5 * w * slope), (w, h + 0.5 * w * slope), (w, h + 30), (-w, h + 30)]
            )
            .close()
            .extrude(length, both=True)
        )
    elif kind == "shaft":
        result = xy.circle(w / 2).extrude(h / 3)
        for ratio in (0.72, 0.44):
            result = result.faces(">Z").workplane().circle(w * ratio / 2).extrude(h / 3)
    else:
        base, depth = rng.uniform([16, 7], [20, 9])
        b = base / 2
        result = stock.cut(
            cq.Workplane("YZ")
            .polyline([(-b, h - depth), (b, h - depth), (0.6 * b, h + 1), (-0.6 * b, h + 1)])
            .close()
            .extrude(w, both=True)
        )
    shape = result.val().translate(tuple(rng.uniform(-25, 25, 3)))
    require(
        shape.isValid() and len(shape.Solids()) == 1 and 0 < shape.Volume() < w * length * h,
        "invalid solid",
    )
    return program.tessellate(shape)


def shift(clean, seed, kind):
    from scipy.ndimage import affine_transform

    kind = {"dcorr": "correlated", "dpatch": "patch"}.get(kind, kind)
    if kind in prior.SHIFTS:
        return prior.shift(clean, seed, kind)
    require(kind in ("spikes", "misregistration"), "unknown capture")
    obs = readable.noisy(clean, seed)
    rng = np.random.default_rng([60, 17, *seed])
    for prefix in camera.VIEWS:
        for depth, mask in zip(obs[prefix + "depth_mm"], obs[prefix + "mask"], strict=True):
            if kind == "spikes":
                idx = rng.choice(np.flatnonzero(mask), round(mask.sum() * 0.005), replace=False)
                depth.flat[idx] += rng.uniform(2, 5, len(idx)) * rng.choice([-1, 1], len(idx))
                continue
            angle = np.deg2rad(rng.uniform(-0.3, 0.3))
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s], [s, c]])
            direction = rng.uniform(0, 2 * np.pi)
            translation = (
                rng.uniform(0, 0.4)
                * np.array([np.cos(direction), np.sin(direction)])
                / float(obs["pitch_mm"])
            )
            centre = (np.array(mask.shape) - 1) / 2
            offset = centre - rotation @ (centre + translation)
            # Subpixel motion, normalized interpolation to avoid pulling missing depths toward zero.
            support = affine_transform(mask.astype(float), rotation, offset, order=1)
            mask[:] = support >= 0.5
            values = affine_transform(depth, rotation, offset, order=1)
            depth[:] = np.divide(values, support, out=np.zeros_like(values), where=mask)
    return obs


def drafted_box(i, *, domain=START["extra"]):
    """Same draw and 12° walls as A6, using a ruled loft to avoid invalid tapers."""
    import cadquery as cq

    rng = np.random.default_rng([domain, i])
    w, length, h = rng.uniform([68, 62, 24], [100, 92, 42])
    rng.uniform(7, 11)
    rng.uniform(5, 9)
    inset = h * np.tan(np.deg2rad(12))
    obj = (
        cq.Workplane("XY", origin=(0, 0, -h / 2))
        .rect(w, length)
        .workplane(offset=h)
        .rect(w - 2 * inset, length - 2 * inset)
        .loft(ruled=True)
    )
    shape = obj.val().translate(tuple(rng.uniform(-25, 25, 3)))
    require(shape.isValid() and len(shape.Solids()) == 1 and shape.Volume() > 0, "invalid loft")
    return program.tessellate(shape)


def generate(panel, i):
    index = START[panel] + i
    truth = None
    group = ""
    if panel == "new":
        tri = novel(i)
        group, count = NEW[i // 20], (1, 1, 1, 1, 0, 0, 0, 1)[i // 20]
    elif panel == "extra":
        tri = (
            drafted_box(i)
            if common.A6[i // 24] == "draft-12"
            else common.extra(i, domain=START[panel])
        )
        group, count = common.A6[i // 24], common.A6_COUNTS[i // 24]
    elif panel == "novel":
        tri = old.novel(i, domain=START[panel])
        group, count = old.NOVEL[i // 24], old.COUNTS[i // 24]
    elif panel == "scope":
        tri = prior.scope(i, domain=START[panel])
        group, count = prior.KINDS[i // 20], (2, 2, 2, 1, 1, 1, 1, 2)[i // 20]
    else:
        held = panel == "held"
        truth, tri = readable.sample(i if panel == "train" else index, held=held)
        group = programs.HOLDOUTS[index % 5] if held else ""
        require(programs.holdouts(truth) == ((group,) if held else ()), "split mismatch")
        count = sum(row[0] in program.CUTS for row in truth)
    seed = [60, index]
    label, target, clean = scan_frame.capture(truth, tri, seed)
    obs = (
        shift(clean, seed, panel)
        if panel in (*SHIFTS, "dcorr", "dpatch")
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


def recapture(folder, panel, i):
    """Reuse the exact posed mesh for all conditions of a paired design."""
    source = "dev" if panel in ("dcorr", "dpatch") else "ordinary"
    path = folder / (old.key(source, i) + ".npz")
    if panel == source or panel not in (*SHIFTS, "dcorr", "dpatch") or not path.exists():
        return generate(panel, i)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        target = data["target"]
        clean = camera.render(target, dict(center_mm=data["center_mm"], pitch_mm=data["pitch_mm"]))
    obs = shift(clean, [60, START[panel] + i], panel)
    meta.update(panel=panel, camera=camera.camera_digest(obs))
    return dict(metadata=json.dumps(meta, allow_nan=False), target=target, **obs)


def prepare(job):
    folder, p, i = job
    name = old.key(p, i)
    path = folder / (name + ".npz")
    if not path.exists():
        common.cool()
        data = deadline.bounded(180, recapture, folder, p, i)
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
