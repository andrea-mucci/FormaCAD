"""Measure controls before regrading archived programs. No learned inference."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import camera, readable
from formacad.data.private_io import disable_crash_dumps, read_unique
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts.check_readability import cool, folder, read, warm, write

START = 32000000
SEEDS = (5701, 5702, 5703)


def changed(code, *, position=False):
    """Use a valid dimension edit chosen without consulting the shape score."""
    for i, row in enumerate(code):
        if row[0] not in program.CUTS:
            continue
        fields = program.SPEC[row[0]]
        names = (
            ("x",)
            if position
            else ("depth", "diameter", "width", "length", "mouth", "shoulder", "x", "y")
        )
        for name in names:
            if name not in fields:
                continue
            j = fields.index(name) + 1
            if name == "depth" and not row[j]:
                continue
            for sign in (1, -1):
                trial = deepcopy(code)
                trial[i][j] += sign * 3
                try:
                    return program.triangles(trial), name
                except Exception:
                    continue
    raise ValueError("no valid dimension edit")


def controls(index):
    code, tri = readable.sample(index)
    stock, groups, placement = readable.split(code)
    if not groups:
        return None
    rotation, shift = scan_frame.pose(tri, index)
    target = tri @ rotation.T + shift
    removed = program.triangles(stock + readable._flatten(groups[1:]) + placement)
    edited, field = changed(code)
    failure = None
    try:
        projected = program.triangles(scan_frame.label(code, rotation, shift))
    except (ValueError, RuntimeError) as exc:
        # A failed auxiliary rebuild earns no credit. Preserve the three mesh controls.
        projected = None
        failure = type(exc).__name__
    scores = {
        "truth": scan_frame.geometry(target, target),
        "removed": scan_frame.geometry(target, removed @ rotation.T + shift),
        "edited": scan_frame.geometry(target, edited @ rotation.T + shift),
        "projected": (0, 0) if projected is None else scan_frame.geometry(target, projected),
    }
    result = dict(field=field, scores=scores, cuts=len(groups))
    if failure:
        result["projected_failure"] = failure
    return result


def sanity_summary(rows):
    require(len(rows) == 500, "missing controls")
    counts = Counter()
    for row in rows:
        counts["field_" + row["field"]] += 1
        counts["projected_failures"] += int("projected_failure" in row)
        for key, (two, three) in row["scores"].items():
            counts[key + "2"] += two
            counts[key + "3"] += three
    return dict(
        n=len(rows),
        **counts,
        passed=counts["truth2"] >= 495 and counts["removed2"] <= 25 and counts["edited2"] <= 25,
    )


def diagnose(index, missed, position):
    """Distinguish hidden, sub-block and registration misses on the original controls."""
    source, tri = readable.sample(index)
    matrix, shift = scan_frame.pose(tri, index)
    target = tri @ matrix.T + shift
    counts = Counter(n=1)
    if missed:
        edited, _ = changed(source)
        frame = dict(
            center_mm=scan_frame._center(target),
            pitch_mm=(max(np.ptp(target, axis=(0, 1))) + 8) / 126,
        )
        before, after = (
            camera.render(target, frame),
            camera.render(edited @ matrix.T + shift, frame),
        )
        if not scan_frame.blocks(before, after)[0]:
            counts["passes_only_after_registration"] += 1
        else:
            any_bad = False
            for prefix in camera.VIEWS:
                a, b = (v[prefix + "mask"] for v in (before, after))
                delta = abs(before[prefix + "depth_mm"].astype(float) - after[prefix + "depth_mm"])
                any_bad |= bool(np.any((a != b) | (a & b & (delta > 1))))
            counts["isolated_bad_pixels" if any_bad else "no_bad_pixel"] += 1
    if position:
        try:
            edited, _ = changed(source, position=True)
        except ValueError:
            counts["no_valid_x_edit"] += 1
        else:
            two, three = scan_frame.geometry(target, edited @ matrix.T + shift)
            counts.update(x_rejected2=1 - two, x_rejected3=1 - three)
    return counts


def diagnostic_worker(job):
    out, index, missed, position = job
    if not (missed or position):
        return {"n": 1}
    path = out / f"{index}.json"
    if not path.exists():
        cool()
        write(path, deadline.bounded(60, diagnose, index, missed, position))
    return read_unique(path)


def diagnose_panel(root, workers, position):
    source = root / "sanity"
    gate = read_unique(source / "summary.json")
    require(gate["scorer"] == fingerprint(), "different scorer")
    out = root / ("position" if position else "diagnosis")
    folder(out)
    jobs = []
    for index in range(START, START + 2000):
        row = read_unique(source / f"{index}.json")
        if row is not None:
            jobs.append((out, index, bool(row["scores"]["edited"][0]), position))
        if len(jobs) == 500:
            break
    require(len(jobs) == 500, "incomplete controls")
    counts = Counter()
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        for record in pool.map(diagnostic_worker, jobs, buffersize=workers * 2):
            counts.update(record)
    require(
        counts["no_bad_pixel"]
        + counts["isolated_bad_pixels"]
        + counts["passes_only_after_registration"]
        == gate["edited2"],
        "unexplained misses",
    )
    write(out / "summary.json", dict(counts, scorer=fingerprint()))
    print(json.dumps(counts, sort_keys=True))


@lru_cache(maxsize=1)
def _seal(root):
    return read_unique(root / "test.json")


def originals(root, index):
    stem = f"test-{index:04d}-0"
    sha = _seal(root)[stem]
    meta, _, _ = read(root.parent, stem, sha, target=False)
    pairs = []
    accepted = []
    for seed in SEEDS:
        old = read_unique(root / f"A-96000-{seed}" / "test" / (stem + ".json"))
        require(
            old["camera"] == meta["camera"] and old["sha"] == sha, "different archived draft panel"
        )
        raw, fitted = (old["drafts"][arm] for arm in ("e", "f"))
        pairs.append([raw, fitted])
        accepted.append(old["fit"]["accepted"])
    return meta, pairs, accepted


def digest_json(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True).encode()).hexdigest()


def regenerate(index, pairs):
    source, tri = readable.sample(6000000 + index)
    matrix, shift = scan_frame.pose(tri, 576000000 + index, legacy=True)
    label = scan_frame.label(source, matrix, shift)
    target = tri @ matrix.T + shift
    obs = readable.noisy(readable.clean(tri, 576000000 + index), 586000000 + index)
    require(len(pairs) == len(SEEDS), "incomplete archive")
    rows = []
    for raw, fitted in pairs:
        first = scan_frame.grade(label, raw, target)
        scores = dict(
            e=first, f=first if raw == fitted else scan_frame.grade(label, fitted, target)
        )
        rows.append(scores)
    return dict(
        camera=camera.camera_digest(obs),
        truth=digest_json(source),
        drafts=digest_json(pairs),
        scores=rows,
        scorer=fingerprint(),
    )


def reconcile(meta, pairs, accepted, result):
    require(result["scorer"] == fingerprint(), "different scorer")
    require(result["camera"] == meta["camera"], "legacy capture mismatch")
    require(result["truth"] == digest_json(meta["truth"]), "different archived design")
    require(result["drafts"] == digest_json(pairs), "different archived drafts")
    rows = []
    for seed, returned, scores in zip(SEEDS, accepted, result["scores"], strict=True):
        require(set(scores) == {"e", "f"}, "missing score")
        for score in scores.values():
            for field in ("executable", "exact", "complete", "geometry", "geometry3"):
                require(type(score[field]) is int and score[field] in (0, 1), "invalid score")
        rows.append(dict(seed=seed, cuts=meta["cuts"], returned=returned, scores=scores))
    return rows


def archived(root, index):
    meta, pairs, accepted = originals(root, index)
    return reconcile(meta, pairs, accepted, regenerate(index, pairs))


def replay_summary(rows):
    require(len(rows) == 2000, "missing legacy cases")
    totals = {}
    for batch in rows:
        for row in batch:
            for arm, grade in row["scores"].items():
                groups = [arm]
                if row["returned"] and arm == "f":
                    groups.append("returned")
                for group in groups:
                    for cut in ("all", str(row["cuts"]) if row["cuts"] < 3 else "3-4"):
                        counter = totals.setdefault(f"{row['seed']}/{group}/{cut}", Counter())
                        counter["n"] += 1
                        counter.update({k: v if type(v) is int else 1 for k, v in grade.items()})
    return totals


def worker(job):
    out, archive, index = job
    path = out / f"{index}.json"
    if path.exists():
        return read_unique(path)
    cool()
    if archive:
        _seal(archive)
    result = (
        deadline.bounded(120, archived, archive, index)
        if archive
        else deadline.bounded(60, controls, index)
    )
    write(path, result)
    return result


def fingerprint():
    return hashlib.sha256(Path(scan_frame.__file__).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--archive", type=Path, help="Gen-57 eval directory. Requires passing controls."
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--diagnose",
        choices=("misses", "position"),
        help="Investigate control misses, optionally add a separate 3 mm X location test.",
    )
    args = parser.parse_args()
    os.umask(0o077)
    disable_crash_dumps()
    if args.diagnose:
        require(not args.archive, "choose diagnosis or replay")
        return diagnose_panel(args.root, args.workers, args.diagnose == "position")
    out = args.root / ("replay" if args.archive else "sanity")
    folder(out)
    digest = fingerprint()
    if args.archive:
        gate = read_unique(args.root / "sanity" / "summary.json")
        require(gate["passed"] and gate["scorer"] == digest, "score sanity required")
    version = out / "scorer.json"
    if not version.exists():
        write(version, digest)
    require(read_unique(version) == digest, "use a new directory for changed scorer")
    indices = range(2000) if args.archive else range(START, START + 2000)
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=warm) as pool:
        jobs = ((out, args.archive, index) for index in indices)
        for row in pool.map(worker, jobs, buffersize=args.workers * 2):
            if row is None:
                continue
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), flush=True)
            if not args.archive and len(rows) == 500:
                break
    summary = replay_summary(rows) if args.archive else sanity_summary(rows)
    write(out / "summary.json", dict(summary, scorer=digest))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
