"""Optional feedback arm. Cache camera-space renders of every teacher-forced state."""

import argparse
import json
import os
from pathlib import Path
import random

import numpy as np

from formacad.data import camera, readable
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from scripts import check_readability as common
from scripts.generate_readable import write


def states(code, frame, seed):
    """Blank, each clean prefix (including STOP), then one perturbed prefix.

    Feedback is an upright editable draft in the observation frame. Do not
    apply the scanner's unobservable residual tilt to the feedback.
    """
    stock, groups, pose = readable.split(code)
    meshes, _ = readable._sequence(*readable._base(stock), groups, pose)
    _, _, action, perturb = readable._perturb(stock, groups, pose, random.Random(seed))
    targets = [[], *groups, [], action]
    depth = [np.full((6, 128, 128), np.nan, np.float32)]
    for mesh in [*meshes, perturb]:
        render = camera.render(mesh, frame)
        image = np.concatenate(
            [np.where(render[p + "mask"], render[p + "depth_mm"], np.nan) for p in camera.VIEWS]
        )
        require(np.isfinite(image).any(), "empty prefix")
        depth.append(image)
    require(len(targets) == len(depth), "missing prefix")
    return targets, depth


def build(path, output, start):
    arrays = dict(source=common.digest(path))
    with np.load(path, allow_pickle=False) as data:
        codes, centers, pitches = [data[k] for k in ("program", "center_mm", "pitch_mm")]
    for i, j in np.ndindex(codes.shape):
        frame = dict(center_mm=centers[i, j], pitch_mm=pitches[i, j])
        targets, depth = states(json.loads(codes[i, j]), frame, f"scan-prefix:{start + i}:{j}")
        arrays[f"actions_{i}_{j}"] = json.dumps(targets)
        arrays[f"depth_{i}_{j}"] = np.stack(depth)
    write(output, arrays)


def worker(job):
    source, output, start = job
    path = readable._path(output, start)
    if not path.exists():
        common.cool()
        deadline.bounded(900, build, readable._path(source, start), path, start)
    return dict(start=start, sha256=common.digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--count", type=int, choices=(2560, 96000), default=96000)
    parser.add_argument("--temporary", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    require(args.source.resolve() != args.output.resolve(), "use a separate destination")
    common.folder(args.output)
    jobs = ((args.source, args.output, i) for i in range(0, args.count, readable.SHARD))
    rows = list(common.pooled(worker, jobs, args.workers, common.warm))
    if not args.temporary:
        common.freeze(args.output / f"manifest-{args.count}.json", rows)
