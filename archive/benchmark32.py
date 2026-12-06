"""Paired STEP replay or fresh inference. Only score references after selection."""

from formacad._modules import implementation
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import numpy as np
import torch
from . import (
    benchmark31,
    edit32,
    generate31,
    generate32,
    grid28,
    hull32,
    loft19_eval,
    organic16 as o,
    repair29,
    ribbon31,
    sections23,
)
from .benchmark28 import digest, inventory
from .generate28 import read
from .organic16_mesh import check, targets


def replay(root, base, paired, i, project):
    manifest = read(paired / "manifest.json")
    check(
        manifest["index"] == digest(root / "bounded/index.jsonl")
        and manifest["baseline"] == digest(base / "manifest.json"),
        "wrong historical release",
    )
    old = base / f"case-{i:03}"
    recent = paired / old.name
    check(read(old / "complete.json")["files"] == inventory(old), "changed historical case")
    row = read(recent / "score.json")
    check(row["project"] == project == read(old / "score.json")["project"], "wrong project")
    for path in (old, recent / "tube", recent / "geometry"):
        if read(path / "decision.json")["candidate"]:
            check(row["geometry"] is not None, "unexpected historical return")
            return path
    check(row["geometry"] is None, "missing historical return")
    return None


def score(tri, path):
    if path is None or not read(path / "decision.json")["candidate"]:
        return None
    shape = repair29.reopen(path / "part.step")
    return benchmark31.score(
        tri, loft19_eval.triangles(shape), dict(tunnels=sections23.genus(shape))
    )


def exercise(folder):
    recipe = read(folder / "recipe.json")
    dim = {hull32.SCHEMA: "x", ribbon31.SCHEMA: "width"}.get(recipe["schema"], "height")
    edited = folder / "edited"
    restored = folder / "restored"
    check(
        edit32.edit(folder, f"increase {dim} by 10%", edited)["status"] == "proposal", "edit failed"
    )
    check(edit32.edit(edited, "undo", restored)["status"] == "proposal", "undo failed")
    volumes = [repair29.reopen(p / "part.step").Volume() for p in (folder, edited, restored)]
    check(
        np.allclose(volumes, np.array([1, 1.1, 1]) * volumes[0], rtol=0.001)
        and read(restored / "recipe.json") == recipe,
        "edit round trip changed design",
    )


def summary(rows):
    check(rows and len({r["project"] for r in rows}) == len(rows), "missing or duplicate projects")
    result = dict(
        projects=len(rows),
        changed=sum(r["choice"] not in (None, "prior") for r in rows),
        fixed=0,
        regressed=0,
    )
    for row in rows:
        a, b = row["before"], row["after"]
        if a and b:
            result["fixed"] += int(not a["same_genus"] and b["same_genus"])
            result["regressed"] += int(a["same_genus"] and not b["same_genus"])
    for key in ("before", "after", "unflagged"):
        valid = [r[key] for r in rows if r[key]]
        total = sum(v["iou"] for v in valid)
        result[key] = dict(
            returned=len(valid),
            same_genus=sum(v["same_genus"] for v in valid),
            mean_all=total / len(rows),
            mean_returned=total / len(valid) if valid else None,
        )
    return result


def case(job):
    root, output, base, paired, upstream, i, item = job
    torch.set_num_threads(1)
    project, tri = grid28.source(root, item)
    arrays = targets(tri)[1]
    folder = output / f"case-{i:03}"
    folder.mkdir()
    if upstream is None:
        prior = replay(root, base, paired, i, project)
    else:
        prior = folder / "prior"
        generate31.generate(arrays, prior, upstream=upstream)
    dest = folder / "selected"
    decision = generate32.select(arrays, prior, dest)
    if decision["candidate"] not in (None, "prior"):
        exercise(dest)
    before = score(tri, prior)
    after = before if decision["candidate"] == "prior" else score(tri, dest)
    row = dict(
        project=project,
        choice=decision["candidate"],
        before=before,
        after=after,
        unflagged=after if decision["action"] == "review" else None,
    )
    if paired is not None:
        saved = read(paired / f"case-{i:03}" / "score.json")["geometry"]
        actual = row["before"]
        check(
            (saved is None and actual is None)
            or (
                saved
                and actual
                and saved["same_genus"] == actual["same_genus"]
                and abs(saved["iou"] - actual["iou"]) < 0.002
            ),
            "historical STEP score mismatch",
        )
    o.write(folder / "score.json", row)
    return row


def run(root, output, *, base=None, paired=None, upstream=None, workers=1):
    check((base is None) == (paired is None) == (upstream is not None), "choose replay or fresh")
    check(1 <= workers <= 8, "choose one to eight workers")
    output.mkdir(parents=True)
    o.write(
        output / "manifest.json",
        dict(
            index=digest(root / "bounded/index.jsonl"),
            mode="fresh" if upstream else "replay",
            implementation={
                name: digest(implementation(name))
                for name in (
                    "generate32",
                    "benchmark32",
                    "audit32",
                    "region32",
                    "hull32",
                    "edit32",
                    "profile31",
                )
            },
        ),
    )
    jobs = [
        (root, output, base, paired, upstream, i, item)
        for i, item in enumerate(grid28.cohort(root))
    ]
    if workers == 1:
        rows = list(map(case, jobs))
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(case, jobs))
    result = summary(rows)
    o.write(output / "rows.json", rows)
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    old = sub.add_parser("replay")
    old.add_argument("--base", type=Path, required=True)
    old.add_argument("--paired", type=Path, required=True)
    old.add_argument("--output", type=Path, required=True)
    new = sub.add_parser("fresh")
    generate32.options(new)
    for cmd in (old, new):
        cmd.add_argument("--workers", type=int, default=1)
        cmd.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    options = (
        dict(base=args.base, paired=args.paired)
        if args.mode == "replay"
        else dict(upstream=generate32.upstream(args))
    )
    print(run(args.root, args.output, workers=args.workers, **options))
