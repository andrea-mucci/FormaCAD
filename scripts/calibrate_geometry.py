"""Freeze paired geometry controls before evaluating any learned draft."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
from itertools import count
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import camera, readable
from formacad.data.private_io import read_unique
from formacad.eval import geometry_v3, scan_frame
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts.check_readability import cool, folder, warm, write

START = 54_000_000
DELTAS = (0.5, 1.0, 1.5, 2.0, 3.0)


def edits(code):
    """Use one field and direction throughout the curve, chosen before scoring."""
    for i, row in enumerate(code):
        if row[0] not in program.CUTS:
            continue
        fields = program.SPEC[row[0]]
        for name in ("depth", "diameter", "width", "length", "mouth", "shoulder", "x", "y"):
            if name not in fields:
                continue
            j = fields.index(name) + 1
            if name == "depth" and not row[j]:
                continue
            for sign in (1, -1):
                trial = deepcopy(code)
                shapes = {}
                try:
                    for amount in reversed(DELTAS):
                        trial[i][j] = row[j] + sign * amount
                        shapes[str(amount)] = program.triangles(trial)
                except (ValueError, RuntimeError):
                    continue
                return name, shapes
    raise ValueError("no valid paired edit")


def generate(index, path):
    code, tri = readable.sample(index)
    stock, groups, placement = readable.split(code)
    data = {}
    if groups:
        matrix, shift = scan_frame.pose(tri, index)
        target = tri @ matrix.T + shift
        name, shapes = edits(code)
        shapes["removed"] = program.triangles(stock + readable._flatten(groups[1:]) + placement)
        shapes["truth"] = tri
        data.update(field=name, target=target)
        for key, shape in shapes.items():
            draft = shape @ matrix.T + shift
            rotation, offset = scan_frame.register(target, draft)
            data[key] = draft @ rotation.T + offset
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, **data)
    temp.replace(path)


def prepare(job):
    root, index = job
    path = root / f"{index}.npz"
    fresh = not path.exists()
    if fresh:
        cool()
        deadline.bounded(300, generate, index, path)
    with np.load(path, allow_pickle=False) as data:
        if not data.files:
            return False
    score(path, cooled=fresh)
    return True


def panel(root, workers):
    folder(root)
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        indices = []
        for i, ok in enumerate(
            pool.map(prepare, ((root, i) for i in count(START)), buffersize=2 * workers), START
        ):
            if ok:
                indices.append(i)
                if len(indices) % 10 == 0:
                    print(len(indices), flush=True)
                if len(indices) == 500:
                    break
    return indices


CASES = ("truth", "removed", *map(str, DELTAS))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(
            field=str(data["field"]),
            scores={k: geometry_v3.paired(data["target"], data[k]) for k in CASES},
        )


def score(path, *, cooled=False):
    dest = path.with_suffix(".json")
    source = digest(path)
    scorer = digest(geometry_v3.__file__)
    if dest.exists():
        row = read_unique(dest)
        if row.get("source") == source and row.get("scorer") == scorer:
            return row
    if not cooled:
        cool()
    result = deadline.bounded(300, measure, path)
    row = dict(result, source=source, scorer=scorer)
    write(dest, row)
    return row


def summarize(rows, limit):
    require(len(rows) == 500, "need exactly 500 paired controls")
    counts = {}
    for key in CASES:
        values = [row["scores"][key] for row in rows]
        counts[key] = dict(
            two=sum(v[0] for v in values),
            three=sum(v[1] for v in values),
            v3=sum(v[2] is not None and v[2] <= limit for v in values),
        )
    passed = (
        counts["truth"]["v3"] >= 495
        and counts["removed"]["v3"] <= 25
        and counts["1.0"]["v3"] >= 450
        and counts["2.0"]["v3"] <= 50
    )
    return dict(
        n=len(rows),
        limit_mm=limit,
        counts=counts,
        fields=dict(Counter(row["field"] for row in rows)),
        passed=passed,
    )


def aggregate(indices, rows):
    scorer = digest(geometry_v3.__file__)
    require(all(row["scorer"] == scorer for row in rows), "control scored by another metric")
    binding = json.dumps(list(zip(indices, rows, strict=True)), sort_keys=True, allow_nan=False)
    return dict(
        summarize(rows, geometry_v3.LIMIT_MM),
        binding=hashlib.sha256(binding.encode()).hexdigest(),
        last=indices[-1],
        scorer=scorer,
        registration=digest(scan_frame.__file__),
        protocol=digest(__file__),
        generator=digest(readable.__file__),
        kernel=digest(program.__file__),
        camera=digest(camera.__file__),
    )


def verified(root, *, check_meshes=False):
    """Require the same controls and scorer before inference, even if a target missed."""
    summary = read_unique(root / "summary.json")
    indices = []
    rows = []
    require(START + 499 <= summary["last"] < START + 2000, "invalid control range")
    for i in range(START, summary["last"] + 1):
        path = root / f"{i}.npz"
        with np.load(path, allow_pickle=False) as data:
            if not data.files:
                continue
        row = read_unique(path.with_suffix(".json"))
        if check_meshes:
            require(row["source"] == digest(path), "changed control mesh")
        indices.append(i)
        rows.append(row)
    require(aggregate(indices, rows) == summary, "changed calibration")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    ids = panel(args.root, args.workers)
    rows = [read_unique(args.root / f"{i}.json") for i in ids]
    summary = aggregate(ids, rows)
    path = args.root / "summary.json"
    if path.exists():
        require(read_unique(path) == summary, "refusing to replace frozen controls")
    else:
        write(path, summary)
    verified(args.root, check_meshes=True)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
