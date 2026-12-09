"""Non-learned comparison on the same confirmation captures. No evaluation fitting."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import camera, readable
from formacad.eval import programs, scan_frame
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from scripts import check_detail, check_readability as common, detail_panel as panel


def neighbors(root, seal):
    queries, centers = [], []
    for key, sha in seal.items():
        _, obs, _ = panel.read(root, key, sha)
        queries.append(common.describe(obs))
        centers.append(obs["center_mm"])
    q = np.vstack(queries)
    best = np.full(len(q), np.inf)
    found = [None] * len(q)
    for start in range(0, 96000, 64):
        with np.load(readable._path(root / "train", start), allow_pickle=False) as data:
            views = {}
            for k in camera.CAMERA_FIELDS:
                array = data[k]
                views[k] = array.reshape((-1, *array.shape[2:]))
            codes = data["program"].flatten()
        x = common.describe(views)
        distances = (x * x).sum(1) - 2 * (q @ x.T)
        for j, i in enumerate(distances.argmin(1)):
            if distances[j, i] < best[j]:
                best[j] = distances[j, i]
                code = json.loads(codes[i])
                move = np.asarray(code[-1][1:]) + centers[j] - views["center_mm"][i]
                found[j] = code[:-1] + [["move", *move.tolist()]]
    require(all(found), "missing retrieval")
    return dict(zip(seal, found, strict=True))


def score(job):
    root, key, sha, neighbor = job
    path = root / "controls" / (key + ".json")
    if path.exists():
        require(common.read_unique(path)["sha"] == sha, "changed control capture")
        return
    common.cool()
    meta, obs, target = panel.read(root, key, sha)
    truth = meta.pop("truth")
    try:
        rule = deadline.bounded(90, programs.rules, common.stock_family, common.pool64(obs))
    except (TimeoutError, RuntimeError):
        rule = None
    row = dict(**meta, sha=sha)
    for k, code in dict(
        fixed=programs.FIXED, box=programs.box(obs), nearest=neighbor, rule=rule
    ).items():
        try:
            row[k] = deadline.bounded(120, scan_frame.grade, truth, code, target)
        except (RuntimeError, TimeoutError) as exc:
            row[k] = dict(failure=type(exc).__name__)
    common.freeze(path, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--panel-digest")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root
    check_detail.gate(root)
    require((root / "selection.json").exists(), "lock selection first")
    seal = check_detail.captures(root, "test", args.panel_digest)
    seal = {k: v for k, v in seal.items() if k.startswith("test-")}
    common.folder(root / "controls")
    bank = root / "controls/neighbors.json"
    if not bank.exists():
        common.freeze(bank, neighbors(root, seal))
    found = common.read_unique(bank)
    jobs = ((root, k, v, found[k]) for k, v in seal.items())
    for _ in common.pooled(score, jobs, args.workers, common.warm):
        pass


if __name__ == "__main__":
    main()
