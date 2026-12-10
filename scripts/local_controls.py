"""Private pre-use controls for rim edits, addition and continuous dimension fits."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

from scipy.spatial.transform import Rotation

from formacad.data import readable
from formacad.eval import scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from formacad.solvers import local_search, type_search
from scripts import check_dimension_fit, check_readability as common

START = dict(rim=54100000, add=54200000, dimensions=54300000)


def oracle(index):
    source, tri = readable.sample(index)
    matrix, _ = scan_frame.pose(tri, index)
    _, _, z, w = Rotation.from_matrix(matrix).as_quat()
    twist = Rotation.from_euler("z", 2 * math.atan2(z, w))
    tilt = (Rotation.from_matrix(matrix) * twist.inv()).as_euler("xyz", degrees=True).tolist()
    truth, _, clean = scan_frame.capture(source, tri, index)
    return truth, tilt, readable.noisy(clean, index)


def case(task, index):
    truth, tilt, obs = oracle(index)
    stock, groups, pose = readable.split(truth)
    scene = type_search.Scene(obs)
    if task == "rim":
        rims = [i for i, row in enumerate(truth) if row[0] in program.EDGES]
        if not rims:
            return None
        base = scene.render(truth, tilt)
        values = Counter(rims=len(rims))
        for i in rims:
            trial = [row.copy() for row in truth]
            trial[i][0] = type_search.SIBLING[truth[i][0]]
            try:
                left, right = [local_search.refit(scene, c, tilt, i) for c in (truth, trial)]
                result = local_search.pair(scene, base, left, right, "rim", i)
                values["changed"] += int(result["gain"] > 0.1)
                values["uncertain"] += int(abs(result["fair"]["margin"]) < 0.2)
            except Exception:
                values["failed_rims"] += 1
        return dict(values)
    if task == "add":
        if not groups:
            return None
        base = scene.render(truth, tilt)
        deleted = scene.render(stock + readable._flatten(groups[1:]) + pose, tilt)
        values = Counter()
        for key, draft in (("spurious", base), ("accepted", deleted)):
            trial = local_search.addition(scene, draft)
            if trial:
                values[key + "_proposed"] += 1
                if trial["gain"] > 0.1:
                    values[key] += 1
                    if key == "accepted":
                        diff = scan_frame.errors(truth, trial["candidate"])
                        values["restored"] += int(diff is not None)
                        values["all_numbers"] += int(diff is not None and scan_frame.close(diff))
        return dict(values)
    if len(groups) not in (1, 2):
        return None
    start, _ = check_dimension_fit.perturb(truth, index)
    fitted, info = local_search._refine(start, obs, 0.1, 0.2, False, False, False)
    return dict(
        before=int(scan_frame.close(scan_frame.errors(truth, start))),
        after=int(scan_frame.close(scan_frame.errors(truth, fitted))),
        fit_error=int(info.get("fit_error", False)),
    )


def worker(job):
    directory, task, index = job
    path = directory / f"{index}.json"
    if not path.exists():
        common.cool()
        try:
            row = deadline.bounded(180, case, task, index)
        except (RuntimeError, TimeoutError):
            row = dict(failed=1)
        common.freeze(path, row)
    return common.read_unique(path)


def source(task):
    root = Path(__file__).resolve().parents[1]
    files = (
        "scripts/local_controls.py",
        "scripts/check_dimension_fit.py",
        "formacad/data/programs.py",
        "formacad/data/readable.py",
        "formacad/data/camera.py",
        "formacad/kernel/program.py",
        "formacad/kernel/deadline.py",
        "formacad/eval/scan_frame.py",
        "formacad/eval/programs.py",
        *(
            f"formacad/solvers/{name}.py"
            for name in ("type_search", "program_fit", "surface_fit", "tool_rays", "local_search")
        ),
    )
    return dict(
        task=task, start=START[task], files={name: common.digest(root / name) for name in files}
    )


def seal(directory, task):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "source.json"
    if not path.exists():
        require(not list(directory.glob("*.json")), "unbound old controls")
    common.freeze(path, source(task))


def small(path):
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size < 16384, "invalid result"
    )
    return common.read_unique(path)


def tally(task, rows):
    total = Counter()
    for row in rows:
        if row is not None:
            require(
                type(row) is dict and all(type(v) is int and v >= 0 for v in row.values()),
                "invalid control count",
            )
            require(not (set(row) & {"n", "enable", "last", "binding"}), "reserved control field")
            total.update(row)
            total["n"] += 1
            if total["n"] == 500:
                break
    require(total["n"] == 500, "incomplete controls")
    if task == "add":
        total["enable"] = bool(not total["failed"] and total["restored"] > 5 * total["spurious"])
    return dict(total)


def read_rows(directory, task):
    require(small(directory / "source.json") == source(task), "control code changed")
    rows = []
    count = 0
    for i in range(START[task], START[task] + 10000):
        row = small(directory / f"{i}.json")
        rows.append(row)
        count += int(row is not None)
        if count == 500:
            break
    return rows


def summary(task, rows):
    binding = hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(**tally(task, rows), last=START[task] + len(rows) - 1, binding=binding)


def verified(root, task):
    directory = root / "local-controls" / task
    record = summary(task, read_rows(directory, task))
    require(record == small(directory / "summary.json"), "changed control results")
    return record


def ingest(root, task, incoming):
    """Check all overlapping local results and replay first, middle and last eligible cases."""
    directory = root / "local-controls" / task
    seal(directory, task)
    record = verified(incoming, task)
    rows = read_rows(incoming / "local-controls" / task, task)
    require(summary(task, rows) == record, "changed incoming results")
    indices = [i for i, row in enumerate(rows) if row is not None]
    for i in (indices[0], indices[249], indices[-1]):
        common.cool()
        require(
            deadline.bounded(180, case, task, START[task] + i) == rows[i], "local replay differs"
        )
    overlap = 0
    for i, row in enumerate(rows, START[task]):
        path = directory / f"{i}.json"
        if path.exists():
            require(small(path) == row, "local overlap differs")
            overlap += 1
    for i, row in enumerate(rows, START[task]):
        common.freeze(directory / f"{i}.json", row)
    common.freeze(directory / "summary.json", record)
    print("verified overlap", overlap, "replays", 3)
    return verified(root, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("task", choices=START)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--import-from", type=Path)
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    directory = args.root.resolve() / "local-controls" / args.task
    require(
        not any((p / ".git").exists() for p in (directory, *directory.parents)),
        "private output only",
    )
    if args.import_from:
        result = ingest(args.root, args.task, args.import_from)
    elif args.verify:
        result = verified(args.root, args.task)
    else:
        seal(directory, args.task)
        start = START[args.task]
        jobs = ((directory, args.task, i) for i in range(start, start + 10000))
        tally(args.task, common.pooled(worker, jobs, args.workers, common.warm))
        common.freeze(
            directory / "summary.json", summary(args.task, read_rows(directory, args.task))
        )
        result = verified(args.root, args.task)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
