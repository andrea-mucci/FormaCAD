"""Generate independent centred-pose development, confirmation and scope captures."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np

from formacad.data import camera, programs, readable
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts import check_readability as common

START = dict(
    test=30000000,
    held=30100000,
    audit=30200000,
    extra=30300000,
    novel=30400000,
    dev=33000000,
    train=33100000,
)
SIZE = dict(test=2000, held=320, audit=264, extra=264, novel=264, dev=1000, train=1000)
NOVEL = (
    "triangle",
    "D-shaft",
    "dimple",
    "corner",
    "angled-slot",
    "boss",
    "cone",
    "shell",
    "radial",
    "stepped-pocket",
    "slot-pair",
)
COUNTS = (1, 1, 1, 1, 1, 0, 0, 1, 1, 2, 3)


def novel(i, *, domain=START["novel"]):
    """Independent realizations of Claude's latest descriptions, 24 per class."""
    rng = np.random.default_rng([domain, i])
    w, length, h = rng.uniform([74, 62, 28], [96, 88, 42])
    r = rng.uniform(8, 12)
    z = h / 2
    kind = NOVEL[i // 24]

    def xy(x=0, y=0, b=-z - 1):
        return cq.Workplane("XY", origin=(x, y, b))

    box = cq.Workplane("XY").box(w, length, h)
    if kind == "triangle":
        obj = box.cut(xy().polygon(3, 3 * r).extrude(h + 2))
    elif kind == "D-shaft":
        obj = (
            xy(b=-z)
            .circle(w / 3)
            .extrude(h)
            .cut(xy(w / 2, 0).rect(w * 0.55, length).extrude(h + 2))
        )
    elif kind == "dimple":
        obj = box.cut(xy(b=z + 2).sphere(r))
    elif kind == "corner":
        obj = box.cut(
            xy(w / 2, length / 2)
            .rect(2 * r, 2 * r)
            .extrude(h + 2)
            .rotate((w / 2, length / 2, 0), (w / 2, length / 2, 1), 45)
        )
    elif kind in ("angled-slot", "slot-pair"):
        obj = box.cut(xy().slot2D(3 * r, r, 30 if kind == "angled-slot" else 0).extrude(h + 2))
        if kind == "slot-pair":
            for x in (-w / 3, w / 3):
                obj = obj.cut(xy(x).circle(r / 3).extrude(h + 2))
    elif kind == "boss":
        obj = box.union(xy(b=z).circle(r).extrude(r))
    elif kind == "cone":
        obj = xy(b=-z).circle(w / 3).extrude(h, taper=20)
    elif kind == "shell":
        obj = box.cut(xy(b=3 - z).rect(w - 6, length - 6).extrude(h))
    elif kind == "radial":
        obj = (
            xy(b=-z)
            .circle(w / 3)
            .extrude(h)
            .cut(cq.Workplane("YZ", origin=(-w / 2, 0, 0)).circle(r / 2).extrude(w))
        )
    else:
        require(kind == "stepped-pocket", "unknown class")
        obj = box.cut(xy(b=z - 6).rect(4 * r, 3 * r).extrude(7)).cut(
            xy(b=z - 14).rect(2 * r, r).extrude(15)
        )
    shape = obj.val().translate(tuple(rng.uniform(-25, 25, 3)))
    require(
        shape.isValid() and len(shape.Solids()) == 1 and shape.Volume() > 0, "invalid scope solid"
    )
    return program.tessellate(shape)


def plan(split):
    require(split in ("dev", "test"), "unknown panel")
    for panel in (
        ("train", "dev") if split == "dev" else ("test", "held", "audit", "extra", "novel")
    ):
        for i in range(SIZE[panel]):
            yield panel, i


def key(panel, i):
    return f"{panel}-{i:04d}"


def generate(panel, i):
    index = START[panel] + i
    group = ""
    count = None
    if panel == "audit":
        truth = common.challenge(i, domain=START[panel])
        tri = program.triangles(truth)
        group = common.AUDIT[i // 24]
    elif panel in ("extra", "novel"):
        truth = None
        if panel == "extra":
            tri = common.extra(i, domain=START[panel])
            group, count = common.A6[i // 24], common.A6_COUNTS[i // 24]
        else:
            tri = novel(i)
            group, count = NOVEL[i // 24], COUNTS[i // 24]
    else:
        held = panel == "held"
        truth, tri = readable.sample(i if panel == "train" else index, held=held)
        group = programs.HOLDOUTS[index % 5] if held else ""
        require(programs.holdouts(truth) == ((group,) if held else ()), "split mismatch")
    if count is None:
        count = sum(r[0] in program.CUTS for r in truth)
    signature = common.signature(truth).hex() if truth else None
    label, target, clean = scan_frame.capture(truth, tri, [58, index])
    noise = 0.1 if panel in ("audit", "extra", "novel") else None
    obs = readable.noisy(clean, [58, index], noise=noise)
    meta = dict(
        panel=panel,
        group=group,
        cuts=count,
        truth=label,
        signature=signature,
        camera=camera.camera_digest(obs),
    )
    return dict(metadata=json.dumps(meta, allow_nan=False), target=target, **obs)


def prepare_one(job):
    directory, panel, i = job
    name = key(panel, i)
    path = directory / (name + ".npz")
    if not path.exists():
        common.cool()
        arrays = deadline.bounded(180, generate, panel, i)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        tmp.replace(path)
    return name, common.digest(path)


def binding(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def read(root, name, sha):
    path = root / "panel" / (name + ".npz")
    require(common.digest(path) == sha, "changed capture")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        obs = {k: data[k] for k in camera.CAMERA_FIELDS}
        require(camera.camera_digest(obs) == meta["camera"], "invalid camera")
        return meta, obs, data["target"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--temporary", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    directory = args.root / "panel"
    common.folder(directory)
    jobs = ((directory, p, i) for p, i in plan(args.split))
    rows = dict(common.pooled(prepare_one, jobs, args.workers, common.warm))
    if not args.temporary:
        common.freeze(args.root / (args.split + ".json"), rows)
    print(binding(rows))


if __name__ == "__main__":
    main()
