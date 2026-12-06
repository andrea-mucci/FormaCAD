"""Paired Gen-25 and Gen-26 reconstruction with a common scoring grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

from . import (
    adaptive25,
    benchmark23,
    demo23,
    field26,
    generate26,
    learn18_data,
    loft19_eval as scan,
)
from . import organic16 as o, recovery23, spline25
from .organic16_mesh import check, inspect, targets


def worker(job):
    root, item, dest, weights, timeout = job
    if root:
        row, fp = item
        tri = learn18_data.triangles(root, row)
        check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
        project = row["project_id"]
    else:
        project = item
        tri = demo23.fixture(item)
    arrays = targets(tri)[1]
    a, s, f = weights
    decision, meshes = generate26.generate(
        arrays, adaptive25.load(a), spline25.load(s), field26.load(f), dest, loft_timeout=timeout
    )
    # Scoring starts only after the decision and editable candidates are on disk.
    genus = recovery23.source_genus(tri)
    audit = scan.compare(tri, meshes, 96) if meshes else {}
    scores = {
        k: dict(iou=v["iou"], same_genus=decision["genus"][k] == genus) for k, v in audit.items()
    }
    for name, key in [("previous", "previous"), ("selected", "candidate")]:
        if decision[key]:
            scores[name] = scores[decision[key]]
    result = dict(project=project, genus=genus, scores=scores, choice=decision["candidate"])
    o.write(dest / "score.json", result)
    return result


def summarize(rows):
    check(rows, "empty evaluation")
    methods = {}
    for key in ("previous", "polygon", "spline", "adaptive", "loft", "selected"):
        valid = [r["scores"][key] for r in rows if key in r["scores"]]
        total = sum(v["iou"] for v in valid)
        methods[key] = dict(
            valid=len(valid),
            same_genus=sum(v["same_genus"] for v in valid),
            mean_valid=total / len(valid) if valid else None,
            mean_all=total / len(rows),
        )
    paired = [
        r["scores"]["selected"]["iou"] - r["scores"]["previous"]["iou"]
        for r in rows
        if {"selected", "previous"} <= r["scores"].keys()
    ]
    return dict(
        projects=len(rows),
        methods=methods,
        paired=len(paired),
        paired_delta=sum(paired) / len(paired) if paired else None,
        choices={
            k: sum(r["choice"] == k for r in rows)
            for k in ("polygon", "spline", "adaptive", "loft")
        },
    )


def run(args):
    check(args.loft_timeout is None or args.loft_timeout > 0, "invalid loft timeout")
    root = args.root
    if root:
        from .adapt25 import check_release
        from . import adapt26

        adapt26.check_release(args.field, root)

        check_release(args.attention, root)
    items = benchmark23.release(root, per_project=True) if root else list(demo23.NAMES)
    weights = (args.attention, args.spline, args.field)
    args.output.mkdir(parents=True)
    o.write(
        args.output / "manifest.json",
        dict(
            loft_timeout_seconds=args.loft_timeout,
            weights=[o.digest(f.read_bytes()) for f in weights],
            index=o.digest((root / "bounded/index.jsonl").read_bytes()) if root else None,
        ),
    )
    jobs = [
        (root, item, args.output / (f"case-{i:03}" if root else item), weights, args.loft_timeout)
        for i, item in enumerate(items)
    ]
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        report = summarize(list(pool.map(worker, jobs, chunksize=2)))
    o.write(args.output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("field", "attention", "spline", "output", "root"):
        parser.add_argument("--" + key, type=Path, required=key != "root")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--loft-timeout", type=int, help="Optional seconds per isolated loft attempt"
    )
    os.umask(0o077)
    print(run(parser.parse_args()))
