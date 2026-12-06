"""Train overlap estimation on reviewed originals and evaluate frozen candidate selection."""

from formacad._modules import implementation
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np
import torch

from . import learn18_data, organic16 as o, quality21 as q, thingi_source, transfer20
from .organic16_mesh import check, targets
from .unified19_data import read
from .unified19_external import release


def summary(rows):
    check(rows, "empty evaluation")
    results = {}
    for key in [r["name"] for r in rows[0]["candidates"]] + ["selected", "proposed"]:
        scores = []
        errors = []
        for row in rows:
            decision = row["decision"]
            if key == "proposed" and decision["action"] != "propose":
                continue
            name = decision["candidate"] if key in ("selected", "proposed") else key
            candidate = next((r for r in row["candidates"] if r["name"] == name), {})
            scores.append(candidate.get("iou", 0.0))
            if name in decision["estimated_iou"]:
                errors.append(abs(decision["estimated_iou"][name] - scores[-1]))
        results[key] = dict(
            count=len(scores),
            median=float(np.median(scores)) if scores else None,
            mean=float(np.mean(scores)) if scores else None,
            at_least_half=sum(v >= 0.5 for v in scores),
            estimate_mae=float(np.mean(errors)) if errors else None,
        )
    return results


def training_rows(records):
    return [dict(r, project=row["project"]) for row in records for r in row["candidates"]]


def cross_validate(records):
    by_group = {}
    for group in {r["group"] for r in records}:
        by_group[group] = q.fit(training_rows([r for r in records if r["group"] != group]))
    return [dict(r, decision=q.choose(by_group[r["group"]], r["candidates"])) for r in records]


def worker(job):
    root, row, group, paths, hashes, cache, names = job
    torch.set_num_threads(1)
    tri = learn18_data.triangles(root, row)
    _, arrays = targets(tri)
    items = []
    for name in names:
        model_key = name if name in ("large", "previous") else "small"
        code = [
            implementation(n)
            for n in ["quality21", "geometry21", "geometry21_decode", "loft19"]
        ]
        key = o.digest(
            json.dumps(
                [
                    row["sha256"],
                    row["units"],
                    name,
                    hashes[model_key],
                    *[o.digest(f.read_bytes()) for f in code],
                ]
            ).encode()
        )
        path = cache / (key + ".json")
        if not path.exists():
            model = q.load_models({model_key: paths[model_key]})
            candidates, _ = q.candidates(model, arrays, truth=tri, names=[name])
            temp = path.with_suffix(".tmp")
            o.write(temp, candidates[0])
            temp.replace(path)
        items.append(read(path))
    return dict(id=row["asset_id"], project=row["project_id"], group=group, candidates=items)


def run(args):
    paths = q.paths(args)
    hashes = q.digest_paths(paths)
    names = [k for k in q.MODES if k not in ("large", "previous") or k in paths]
    root = args.root
    if args.fit:
        thingi_source.load(args.fit)
        manifest = read(args.fit / "manifest.json")
        rows = o.inventory(root / "inventory.jsonl")
        ids = manifest["ids"]
        check(all(rows[k] == manifest["provenance"][k] for k in ids), "changed training inventory")
        groups = manifest["groups"]
    else:
        model = read(args.quality)
        check(model["checkpoints"] == hashes, "checkpoint mismatch")
        rows, fp = release(root)
        ids = transfer20.select(rows, args.count)
        check(
            o.digest((root / "bounded/index.jsonl").read_bytes()) in model["protected_indexes"],
            "evaluation index was not protected during training",
        )
        groups = {k: rows[k]["family_id"] for k in ids}
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    args.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    jobs = [(root, rows[k], groups[k], paths, hashes, args.cache, names) for k in ids]
    records = []
    # Recycle workers between groups to bound retained CAD kernel memory.
    for start in range(0, len(jobs), args.workers):
        with ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for row in pool.map(worker, jobs[start : start + args.workers]):
                records.append(row)
                print("Scored", len(records), "of", len(ids), flush=True)
    if args.fit:
        model = q.fit(training_rows(records))
        model.update(
            checkpoints=hashes, protected_indexes=manifest["protected_indexes"], training_ids=ids
        )
        o.write(args.output / "quality.json", model)
        results = cross_validate(records)
        scope = "Leave one connected training group out. Candidate generators frozen."
    else:
        results = [dict(r, decision=q.choose(model, r["candidates"])) for r in records]
        scope = "Frozen transfer on the Gen-20 hash selection. Surface inputs only. No mesh fit."
    report = dict(
        scope=scope
        + " All scores use reopened STEP and 96 squared scanlines. Failures count as zero. Proposed subset excludes requests for more input. Selection always uses registered points, normals and views.",
        checkpoints=hashes,
        summary=summary(results),
        rows=results,
    )
    o.write(args.output / "summary.json", report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    q.arguments(parser)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", type=Path)
    group.add_argument("--quality", type=Path)
    for k in ("root", "output", "cache"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    os.umask(0o077)
    run(parser.parse_args())
