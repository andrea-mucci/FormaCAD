"""Replay checked Gen-28 STEP alternatives, then score observation-only repair."""

from formacad._modules import implementation
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import tempfile

import torch
from . import benchmark28, grid28, organic16 as o, paired28, repair29
from .benchmark28 import digest, inventory
from .generate28 import read
from .organic16_mesh import check, targets


def worker(job):
    root, item, base, dest = job
    torch.set_num_threads(1)
    project, tri = grid28.source(root, item)
    stamp = read(base / "complete.json")
    check(stamp["files"] == inventory(base), "changed baseline files")
    old = read(base / "score.json")
    check(
        old["project"] == project and old["choice"] == read(base / "decision.json")["candidate"],
        "wrong replay case",
    )
    fingerprint = digest(base / "complete.json")
    if dest.exists():
        check(
            read(dest / "complete.json") == dict(baseline=fingerprint, files=inventory(dest)),
            "changed completed case",
        )
        return read(dest / "score.json")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "case"
        decision, meshes = repair29.repair(targets(tri)[1], base, stage)
        before, after = decision["previous"], decision["candidate"]
        keep = before if before and decision["audits"][before]["accepted"] else None
        used = {k: meshes[k] for k in (before, after) if k}
        row = benchmark28.evaluate(
            project, tri, dict(**decision, overlap_only=keep, topology_disagreement=False), used
        )
        scores = row["scores"]
        if keep:
            scores["screen_only"] = scores.pop("overlap_only")
        row.pop("warning")
        row["repaired"] = decision["repaired"]
        o.write(stage / "score.json", row)
        o.write(stage / "complete.json", dict(baseline=fingerprint, files=inventory(stage)))
        stage.rename(dest)
    return row


def summarize(rows):
    result = paired28.compare(rows)
    methods = {}
    for key in ("previous", "screen_only", "selected"):
        valid = [r["scores"][key] for r in rows if key in r["scores"]]
        total = sum(s["iou"] for s in valid)
        methods[key] = dict(
            returned=len(valid),
            mean_all=total / len(rows),
            mean_valid=total / len(valid) if valid else None,
            same_genus=sum(s["same_genus"] for s in valid),
            exact_profiles=sum(s["sections"] == 8 for s in valid),
            overlap_at_least_half=sum(s["iou"] >= 0.5 for s in valid),
        )
    return dict(
        projects=len(rows),
        methods=methods,
        paired=result,
        replacements=sum(r["repaired"] for r in rows),
    )


def run(root, baseline, output, workers, resume=False):
    old = read(baseline / "manifest.json")
    index = digest(root / "bounded/index.jsonl") if root else None
    check(
        old["schema"] == "formacad.benchmark28.v1" and old["index"] == index,
        "wrong baseline release",
    )
    for name, h in old["implementation"].items():
        check(
            digest(implementation(name)) == h, "changed baseline implementation"
        )
    manifest = dict(
        schema="formacad.benchmark29.v1",
        index=index,
        weights=old["weights"],
        baseline=digest(baseline / "manifest.json"),
        implementation={
            k: digest(implementation(k))
            for k in (
                "repair29",
                "benchmark29",
                "paired28",
                "review28",
                "sections23",
                "loft19_eval",
                "organic16_mesh",
            )
        },
    )
    path = output / "manifest.json"
    if resume:
        check(read(path) == manifest, "different run settings")
    else:
        output.mkdir(parents=True)
        o.write(path, manifest)
    jobs = []
    for i, item in enumerate(grid28.cohort(root)):
        name = f"case-{i:03}" if root else item
        jobs.append((root, item, baseline / name, output / name))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(worker, jobs))
    result = summarize(rows)
    pending = output / "summary.tmp"
    o.write(pending, result)
    pending.replace(output / "summary.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    print(run(**vars(args)))
