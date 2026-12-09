"""Optional feedback arm. Cache camera-space renders of every teacher-forced state."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.data import camera, readable
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts import check_readability as common
from scripts.generate_readable import write


def _effective(before, after):
    return np.isfinite([before, after]).all() and 0 < after < before - 1e-10 * min(1, before)


def meshes(stock, groups, pose, counts):
    """Build the same Boolean prefixes as readable._sequence.

    The default mass integral can report a volume increase on a curved cut.
    In that case recompute both integrals on the existing solids. Never alter
    the cutter, the result, the tessellation tolerance or the validity check.
    """
    shape, limits = readable._base(stock)

    def snapshot(solid):
        return program.tessellate(program._valid(readable._world(solid, pose)))

    result = [snapshot(shape)]
    volume = shape.Volume()
    for group in groups:
        for cut in readable.copies(group):
            for tool in program._tools(cut, limits):
                changed = shape._bool_op(
                    (shape,), (tool,), readable.BRepAlgoAPI_Cut(), parallel=False
                )
                remaining = changed.Volume()
                if not _effective(volume, remaining):
                    counts["precise_checks"] += 1
                    require(
                        _effective(shape.Volume(tol=1e-8), changed.Volume(tol=1e-8)),
                        "ineffective tool",
                    )
                    counts["precise_recoveries"] += 1
                shape, volume = changed, remaining
        result.append(snapshot(shape))
    return result


def projected_meshes(index, pose_index, label, frame):
    """Rigidly project the original validated prefix meshes without rebuilding cuts.

    The stored meshes already contain the original yaw. Apply only the new Z
    twist around the original placement point, even when canonicalization has
    absorbed that twist into turned-stock cuts. Never use residual scan tilt.
    """
    original, clean, _ = readable._sample(index)
    seed = [index, pose_index]
    expected, _, obs = scan_frame.capture(original, clean[-1], seed)
    require(expected == label, "replayed scan label differs")
    require(
        all(np.array_equal(obs[k], frame[k]) for k in ("center_mm", "pitch_mm")),
        "replayed scan frame differs",
    )
    require(len(clean) == len(readable.split(label)[1]) + 1, "incomplete replay")
    matrix, _ = scan_frame.pose(clean[-1], seed)
    _, _, z, w = Rotation.from_matrix(matrix).as_quat()
    twist = Rotation.from_quat([0, 0, z, w]).as_matrix()
    origin = np.asarray(original[-1][1:])
    move = np.asarray(label[-1][1:])
    return [(mesh - origin) @ twist.T + move for mesh in clean]


def states(code, frame, seed, *, counts=None, source=None):
    """Blank, each clean prefix (including STOP), then one perturbed prefix.

    Feedback is an upright editable draft in the observation frame. Do not
    apply the scanner's unobservable residual tilt to the feedback.
    """
    stock, groups, pose = readable.split(code)
    if counts is None:
        counts = Counter()
    try:
        clean = meshes(stock, groups, pose, counts)
    except Exception as exc:
        if source is None:
            raise
        counts["rebuild_" + type(exc).__name__] += 1
        clean = projected_meshes(*source, code, frame)
        counts["projected_recoveries"] += 1
    _, _, action, perturb = readable._perturb(stock, groups, pose, random.Random(seed))
    targets = [[], *groups, [], action]
    depth = [np.full((6, 128, 128), np.nan, np.float32)]
    for mesh in [*clean, perturb]:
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
    require(codes.shape == (readable.SHARD, 2), "expected two poses for each design")
    counts = Counter(poses=codes.size, failed=0, completed=0)
    for i, j in np.ndindex(codes.shape):
        frame = dict(center_mm=centers[i, j], pitch_mm=pitches[i, j])
        try:
            targets, depth = states(
                json.loads(codes[i, j]),
                frame,
                f"scan-prefix:{start + i}:{j}",
                counts=counts,
                source=(start + i, j),
            )
        except Exception as exc:
            counts["failed"] += 1
            counts["error_" + type(exc).__name__] += 1
            continue
        arrays[f"actions_{i}_{j}"] = json.dumps(targets)
        arrays[f"depth_{i}_{j}"] = np.stack(depth)
        counts["completed"] += 1
    # A missing state invalidates the entire shard. A retry regenerates it
    # from the same paired source, without substitution or resampling.
    if not counts["failed"]:
        arrays["summary"] = json.dumps(counts, sort_keys=True)
        write(output, arrays)
    return dict(counts)


def worker(job):
    source, output, start = job
    source_path = readable._path(source, start)
    path = readable._path(output, start)
    if not path.exists():
        common.cool()
        try:
            counts = deadline.bounded(900, build, source_path, path, start)
        except (RuntimeError, TimeoutError) as exc:
            # Native crash or timeout leaves every pose in this shard unverified.
            counts = dict(
                poses=2 * readable.SHARD,
                completed=0,
                failed=2 * readable.SHARD,
                **{"shard_" + type(exc).__name__: 1},
            )
    else:
        with np.load(path, allow_pickle=False) as data:
            require(data["source"].item() == common.digest(source_path), "changed paired views")
            counts = json.loads(data["summary"].item())
    if counts["failed"]:
        return None, counts
    require(counts["completed"] == counts["poses"] == 2 * readable.SHARD, "incomplete sidecar")
    return dict(start=start, sha256=common.digest(path)), counts


def release(results, count):
    rows = []
    counts = Counter()
    for row, stats in results:
        counts.update(stats)
        if row is not None:
            rows.append(row)
    print(json.dumps(counts, sort_keys=True), flush=True)
    require(
        not counts["failed"]
        and counts["completed"] == 2 * count
        and [r["start"] for r in rows] == list(range(0, count, readable.SHARD)),
        "incomplete prefix generation: no release",
    )
    return rows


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
    rows = release(common.pooled(worker, jobs, args.workers, common.warm), args.count)
    if not args.temporary:
        common.freeze(args.output / f"manifest-{args.count}.json", rows)
