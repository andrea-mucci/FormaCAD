"""Paired sparse reconstruction. Real case files and aggregates stay local."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import numpy as np

from . import benchmark23, demo23, generate24, generate25, learn18_data, loft19_eval as scan
from . import organic16 as o, recovery23, topology23, observations23
from .organic16_mesh import check, inspect, targets


def worker(job):
    from . import adaptive25, spline25, unified24

    root, item, dest, weights = job
    if root:
        row, fp = item
        tri = learn18_data.triangles(root, row)
        check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
        project = row["project_id"]
    else:
        project = item
        tri = demo23.fixture(item)
    arrays = targets(tri)[1]
    before, attention, spline = weights
    a = np.asarray(unified24.predict_registered(unified24.load(before), arrays)).tolist()
    b = np.asarray(adaptive25.predict_registered(adaptive25.load(attention), arrays)).tolist()
    front = observations23.frame(arrays)[2]
    depth = [topology23.counts(m) for m in topology23.view_masks(front)]
    old, mesh = generate24.generate(arrays, a, dest / "previous")
    current, meshes = generate25.generate(arrays, b, spline25.load(spline), dest / "current")
    if mesh is not None:
        meshes["previous"] = mesh
    # Freeze predictions before examining any reference labels.
    truth = topology23.reference(tri)
    genus = recovery23.source_genus(tri)
    scores = {}
    for name, m in meshes.items():
        decision = old if name == "previous" else current
        scores[name] = dict(
            iou=scan.compare(tri, {name: m}, 96)[name]["iou"],
            same_genus=decision["genus"] == genus,
            sections=benchmark23.profile(truth, decision["decoded"]),
        )
    if current.get("candidate"):
        scores["selected"] = scores[current["candidate"]]
    result = dict(
        project=project,
        genus=genus,
        scores=scores,
        sections={
            k: benchmark23.profile(truth, v)
            for k, v in [("previous", a), ("adaptive", b), ("depth", depth)]
        },
    )
    o.write(dest / "score.json", result)
    return result


def summarize(rows):
    check(len(rows) > 0, "empty evaluation")
    methods = {}
    for name in ("previous", "polygon", "spline", "selected"):
        valid = [r["scores"][name] for r in rows if name in r["scores"]]
        total = sum(v["iou"] for v in valid)
        methods[name] = dict(
            valid=len(valid),
            same_genus=sum(v["same_genus"] for v in valid),
            exact_profiles=sum(v["sections"] == 8 for v in valid),
            mean_valid=total / len(valid) if valid else None,
            mean_all=total / len(rows),
        )
    paired = [r["scores"] for r in rows if "spline" in r["scores"]]
    return dict(
        projects=len(rows),
        sections={k: sum(r["sections"][k] for r in rows) for k in rows[0]["sections"]},
        methods=methods,
        spline_minus_polygon=float(
            np.mean([r["spline"]["iou"] - r["polygon"]["iou"] for r in paired])
        )
        if paired
        else None,
    )


def run(args):
    root = args.root
    if root:
        from .adapt25 import check_release

        check_release(args.attention, root)
    items = benchmark23.release(root, per_project=True) if root else list(demo23.NAMES)
    weights = (args.previous, args.attention, args.spline)
    args.output.mkdir(parents=True)
    o.write(
        args.output / "manifest.json",
        dict(
            weights=[o.digest(f.read_bytes()) for f in weights],
            index=o.digest((root / "bounded/index.jsonl").read_bytes()) if root else None,
        ),
    )
    jobs = [
        (root, item, args.output / (f"case-{i:03}" if root else item), weights)
        for i, item in enumerate(items)
    ]
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        report = summarize(list(pool.map(worker, jobs, chunksize=3)))
    o.write(args.output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "attention", "spline", "output", "root"):
        parser.add_argument("--" + key, type=Path, required=key != "root")
    parser.add_argument("--workers", type=int, default=1)
    os.umask(0o077)
    print(run(parser.parse_args()))
