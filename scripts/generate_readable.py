"""Generate private clean paired scans, with independent native deadlines per shard."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
import signal
from pathlib import Path
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from formacad.data import readable
from formacad.data.private_io import disable_crash_dumps, private_output
from formacad.data.camera import validate_observation
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require


def write(path, values):
    partial = path.with_suffix(".partial")
    with ZipFile(partial, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in values.items():
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    partial.rename(path)


def scans(start):
    codes = []
    retries = []
    cameras = []
    stats = Counter()
    sizes = []
    meshes = []
    for i in range(start, start + readable.SHARD):
        code, prefix, n = readable._sample(i, stats=stats)
        sizes.append(json.dumps([len(tri) for tri in prefix]))
        meshes.extend(prefix)
        tri = prefix[-1]
        codes.append(json.dumps(code, allow_nan=False))
        retries.append(n)
        cameras.append([readable.clean(tri, [i, j]) for j in range(2)])
    return dict(
        program=codes,
        stats=json.dumps(stats),
        sizes=sizes,
        clean_triangles=np.concatenate(meshes),
        rejected=retries,
        **{k: [[obs[k] for obs in pair] for pair in cameras] for k in readable.CAMERA_FIELDS},
    )


def _write(directory, start, source, parent):
    import ctypes
    import sys

    disable_crash_dumps()
    if sys.platform.startswith("linux"):
        # A stopped worker must not outlive an interrupted supervisor.
        if (
            ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0)
            or os.getppid() != parent
        ):
            raise RuntimeError("lost shard supervisor")
    path = readable._path(directory, start)
    if not path.exists():
        values = scans(start) if source is None else readable.prefix_arrays(source, start)
        write(path, values)


def _package_temperature():
    for path in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (path / "type").read_text().strip() == "x86_pkg_temp":
                return int((path / "temp").read_text())
        except (OSError, ValueError):
            continue
    return None


def _wait(child, timeout):
    """Cool only our own shard worker, never changing host power settings.

    Exclude cooling from the native-work allowance, with an additional wall
    cap for persistent overheating. A child PID cannot be reused until reaped.
    """
    remaining = timeout
    wall = time.monotonic() + 14 * timeout
    while child.is_alive() and remaining > 0 and time.monotonic() < wall:
        start = time.monotonic()
        child.join(min(0.5, remaining))
        remaining -= time.monotonic() - start
        if child.is_alive() and (_package_temperature() or 0) >= 92000:
            try:
                os.kill(child.pid, signal.SIGSTOP)
                cool = 0
                while cool < 2 and time.monotonic() < wall:
                    time.sleep(0.5)
                    cool = cool + 1 if (_package_temperature() or 0) <= 87000 else 0
            finally:
                os.kill(child.pid, signal.SIGCONT)


def _job(args):
    directory, start, source, timeout = args
    disable_crash_dumps()
    path = readable._path(directory, start)
    if path.exists():
        return dict(start=start, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    child = mp.get_context("fork").Process(
        target=_write, args=(directory, start, source, os.getpid())
    )
    child.start()
    _wait(child, timeout)
    if child.is_alive():
        child.kill()
        child.join()
    require(child.exitcode == 0, f"failed or timed out at offset {start}")
    path = readable._path(directory, start)
    return dict(start=start, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _ordered(pool, jobs, window):
    # Bound speculative work if a kernel deadline fails. Supports Python 3.12+.
    pending = deque()
    for job in jobs:
        pending.append(pool.submit(_job, job))
        if len(pending) >= window:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def verify(directory, count, source=None):
    """Audit the private release without exposing labels, paths or hashes in reports."""
    entries = json.loads((directory / f"manifest-{count}.json").read_text())
    require(
        [e["start"] for e in entries] == list(range(0, count, readable.SHARD)),
        "incomplete manifest",
    )
    seen = set()
    counts = Counter()
    operations = Counter()
    proposed = Counter()
    faces = Counter()
    perturbations = Counter()
    exposure = Counter()
    exclusions = Counter()
    retries = 0
    for entry in entries:
        start = entry["start"]
        path = readable._path(directory, start)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], "changed shard")
        if source is None:
            rows = readable.load(directory, start)
            require(len(rows) == readable.SHARD, "incomplete scan shard")
            with np.load(path, allow_pickle=False) as data:
                retries += int(data["rejected"].sum())
                exclusions.update(json.loads(data["stats"].item()))
            for i, (code, poses) in enumerate(rows):
                proposed.update(row[0] for row in readable.programs.compose(start + i))
                faces.update(row[1] for row in code if row[0] in program.CUTS)
                require(
                    readable.canonical(code) == code and not readable.programs.holdouts(code),
                    "invalid training target",
                )
                stock, groups, _ = readable.split(code)
                signature = json.dumps(stock + sorted(groups), sort_keys=True)
                key = hashlib.sha256(signature.encode()).digest()
                require(key not in seen, "repeated design modulo placement and cut order")
                seen.add(key)
                counts[len(groups)] += 1
                operations.update(r[0] for r in code)
                for obs in poses:
                    validate_observation(obs)
                    require(
                        obs["mask"].shape == (3, 128, 128)
                        and np.array_equal(obs["mask"], obs["negative_mask"]),
                        "expected clean paired support",
                    )
                require(
                    not np.array_equal(poses[0]["depth_mm"], poses[1]["depth_mm"]), "duplicate pose"
                )
        else:
            with (
                np.load(readable._path(source, start), allow_pickle=False) as scans,
                np.load(path, allow_pickle=False) as side,
            ):
                codes = [json.loads(s) for s in scans["program"]]
                states = [json.loads(s) for s in side["states"]]
                require(len(codes) == len(states) == readable.SHARD, "incomplete prefix shard")
                require(
                    all(np.array_equal(scans[k], side[k]) for k in ("center_mm", "pitch_mm")),
                    "wrong prefix frame",
                )
            for code, choices in zip(codes, states, strict=True):
                stock, groups, pose = readable.split(code)
                counts[len(groups)] += 1
                require(len(choices) == len(groups) + 2, "wrong prefix count")
                for i, (kind, prefix, target, n) in enumerate(choices):
                    require(n > 0, "empty prefix")
                    for label in readable.programs.holdouts(prefix):
                        exposure[kind + "-" + label] += 1
                    if i <= len(groups):
                        require(
                            kind == "clean"
                            and target == (groups[i] if i < len(groups) else [])
                            and prefix == stock + readable._flatten(groups[:i]) + pose,
                            "wrong action",
                        )
                    else:
                        require(
                            kind in ("extra", "missing", "jitter")
                            and (not target or target in groups),
                            "invalid perturbed target",
                        )
                        perturbations[kind] += 1
    require(
        sum(v for key, v in exclusions.items() if key.startswith("design ")) == retries,
        "inconsistent design rejection accounting",
    )
    return dict(
        first_candidate_operations=dict(proposed),
        accepted_cut_faces=dict(faces),
        designs=sum(counts.values()),
        cuts=dict(counts),
        operations=dict(operations),
        rejected=retries,
        exclusions=dict(exclusions),
        perturbations=dict(perturbations),
        intermediate_states_matching_held_tags=dict(exposure),
    )


def _rebuild(directory, index):
    """Independently execute every ordered prefix, starting with new stock each time."""
    start = index - index % readable.SHARD
    i = index - start
    with np.load(readable._path(directory, start), allow_pickle=False) as data:
        code = json.loads(data["program"][i])
        stock, groups, pose = readable.split(code)
        sizes = [json.loads(s) for s in data["sizes"]]
        offset = sum(sum(row) for row in sizes[:i])
        meshes = data["clean_triangles"]
        require(len(sizes[i]) == len(groups) + 1, "wrong prefix count")
        for n, size in enumerate(sizes[i]):
            prefix = stock + readable._flatten(groups[:n]) + pose
            rebuilt = program.build(prefix)
            tri = program.tessellate(rebuilt)
            require(
                np.array_equal(tri, meshes[offset : offset + size]), "different rebuilt triangles"
            )
            offset += size
            if n == 0:
                blank = rebuilt.Volume()
        for j in range(2):
            expected = readable.clean(tri, [index, j])
            require(
                all(np.array_equal(data[k][i, j], expected[k]) for k in readable.CAMERA_FIELDS),
                "different rebuilt scan",
            )
        removals = []
        for n, group in enumerate(groups):
            alone = blank - program.build(stock + group + pose).Volume()
            others = stock + readable._flatten(groups[:n] + groups[n + 1 :]) + pose
            marginal = program.build(others).Volume() - rebuilt.Volume()
            require(alone > 0 and marginal >= 0.9 * alone, "insufficient material removed")
            removals.append(alone)
        require(all(a >= b - 1e-5 for a, b in zip(removals, removals[1:])), "wrong volume order")
        return len(groups)


def replay(directory, indices):
    result = Counter()
    for i in indices:
        n = deadline.bounded(90, _rebuild, directory, int(i))
        result["designs"] += 1
        result["matched_prefixes"] += n + 1
        result["matched_scans"] += 2
        result["checked_marginals"] += n
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prefix-source", type=Path)
    parser.add_argument("--count", type=int, default=192000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=360)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--shards-only",
        action="store_true",
        help="generate synthetic shards without writing a manifest, then seal on the local host",
    )
    parser.add_argument(
        "--replay", type=int, help="independently rebuild this many evenly spaced training designs"
    )
    args = parser.parse_args()
    if args.shards_only and (args.verify or args.replay is not None):
        parser.error("--shards-only is a generation option")
    disable_crash_dumps()
    os.umask(0o077)
    directory = args.directory
    require(args.count > 0 and args.count % readable.SHARD == 0, "whole shards required")
    if not directory.exists():
        private_output(directory)
    require(
        not any((p / ".git").exists() for p in (directory.resolve(), *directory.resolve().parents)),
        "private directory required",
    )
    if args.replay is not None:
        require(
            0 < args.replay <= args.count and not args.prefix_source,
            "invalid replay count or source",
        )
        print(
            json.dumps(
                replay(directory, np.linspace(0, args.count - 1, args.replay, dtype=int)),
                sort_keys=True,
            )
        )
        return
    if args.verify:
        print(json.dumps(verify(directory, args.count, args.prefix_source), sort_keys=True))
        return
    jobs = [
        (directory, start, args.prefix_source, args.timeout)
        for start in range(0, args.count, readable.SHARD)
    ]
    start = time.monotonic()
    results = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for index, entry in enumerate(_ordered(pool, jobs, 2 * args.workers), 1):
            n = index * readable.SHARD
            print(n, round(time.monotonic() - start, 1), flush=True)
            if args.shards_only:
                continue
            results.append(entry)
            if n in (24000, 48000, 96000, args.count):
                path = directory / f"manifest-{n}.json"
                payload = json.dumps(results)
                if path.exists():
                    require(path.read_text() == payload, "changed sealed release")
                else:
                    tmp = path.with_suffix(".partial")
                    tmp.write_text(payload)
                    tmp.replace(path)


if __name__ == "__main__":
    main()
