"""Reopen each STEP before measuring material overlap on the fixed external selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import (
    compare21,
    geometry21,
    learn18_data,
    loft19_eval,
    organic16 as o,
    quality21,
    transfer20,
)
from .organic16_mesh import check, targets
from .unified19_data import read
from .unified19_external import release


def measured(source, mesh, resolution):
    return loft19_eval.compare(source, {"part": mesh}, resolution)["part"]


def evaluate(arrays, source, paths, resolution=96, save=None):
    if "baseline" in paths:
        m = geometry21.load(paths["baseline"])
        try:
            recipe, report = geometry21.generate(m, arrays)
            with tempfile.TemporaryDirectory() as tmp:
                mesh = quality21.inspect_candidate(recipe, Path(tmp) / "cad")
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            return dict(baseline=dict(failure=str(exc)[:180]))
        return dict(
            baseline=dict(operation=report["operation"], **measured(source, mesh, resolution))
        )
    from . import pipeline22

    # Freeze decisions before the scorer receives the source triangles.
    with tempfile.TemporaryDirectory() as tmp:
        folder = save if save is not None else Path(tmp) / "cad"
        decision, meshes = pipeline22.build(arrays, paths, folder)
        scores = {}
        for name in ("unified", "corrected"):
            if name in meshes:
                scores[name] = measured(source, meshes[name], resolution)
            else:
                scores[name] = dict(
                    failure=decision["candidates"].get(name, {}).get("failure", "no valid proposal")
                )
        key = decision["candidate"]
        scores["ranked"] = scores[key] if key else dict(failure="no valid proposal")
        return dict(**scores, decision=decision)


def worker(job):
    root, row, fp, paths, out = job
    if out.exists():
        existing = read(out)
        check(
            existing["id"] == row["asset_id"] and existing["project"] == row["project_id"],
            "changed cached identity",
        )
        return existing
    torch.set_num_threads(1)
    tri = learn18_data.triangles(root, row)
    meta, arrays = targets(tri)
    check(meta["normalized_sha256"] == fp, "changed mesh")
    result = dict(id=row["asset_id"], project=row["project_id"], **evaluate(arrays, tri, paths))
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "record.json"
        o.write(staged, result)
        staged.replace(out)
    return result


def summarize(rows):
    check(rows and len({r["project"] for r in rows}) == len(rows), "need distinct projects")
    result = {}
    for name in ("baseline", "unified", "corrected", "ranked", "proposed"):
        if name != "proposed" and name not in rows[0]:
            continue
        if name == "proposed" and "decision" not in rows[0]:
            continue
        subset = (
            [r["ranked"] for r in rows if r["decision"]["action"] == "propose"]
            if name == "proposed"
            else [r[name] for r in rows]
        )
        values = [r.get("iou", 0.0) for r in subset]
        result[name] = dict(
            count=len(values),
            failed=sum("failure" in r for r in subset),
            mean=float(np.mean(values)) if values else None,
            median=float(np.median(values)) if values else None,
            at_least_half=sum(v >= 0.5 for v in values),
        )
    pairs = {}
    for left, right in [
        ("baseline", "unified"),
        ("unified", "corrected"),
        ("unified", "ranked"),
        ("baseline", "ranked"),
    ]:
        if left in result and right in result:
            pairs[right + "_minus_" + left] = compare21.paired(rows, left, right)
    return dict(scores=result, paired=pairs)


def join(rows, baseline):
    check(len(rows) == len(baseline), "different comparison size")
    for r, b in zip(rows, baseline, strict=True):
        check((r["id"], r["project"]) == (b["id"], b["project"]), "different comparison identities")
    return [dict(r, baseline=b["baseline"]) for r, b in zip(rows, baseline, strict=True)]


def run(root, paths, output, workers=1, count=24, reference=None):
    rows, fp = release(root)
    ids = transfer20.select(rows, count)
    index = o.digest((root / "bounded/index.jsonl").read_bytes())
    if "quality" in paths:
        check(index in read(paths["quality"])["protected_indexes"], "unprotected evaluation index")
    manifest = dict(index=index, ids=ids, checkpoints=quality21.digest_paths(paths), resolution=96)
    output.mkdir(parents=True, exist_ok=True)
    meta = output / "manifest.json"
    if meta.exists():
        check(read(meta) == manifest, "resume inputs changed")
    else:
        check(not any(output.iterdir()), "use an empty destination")
        o.write(meta, manifest)
    files = [output / f"case-{i}.json" for i in range(count)]
    jobs = [
        (root, rows[k], fp[k], paths, f) for k, f in zip(ids, files, strict=True) if not f.exists()
    ]
    for i in range(0, len(jobs), workers):
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for _ in pool.map(worker, jobs[i : i + workers]):
                print("Scored", sum(f.exists() for f in files), "of", count, flush=True)
    results = [read(f) for f in files]
    check([r["id"] for r in results] == ids, "changed case order")
    check(all(r["project"] == rows[r["id"]]["project_id"] for r in results), "changed project")
    if "quality" in paths:
        check(
            all(r["decision"]["checkpoints"] == manifest["checkpoints"] for r in results),
            "changed case weights",
        )
    if reference:
        previous = read(reference)
        check(previous["manifest"]["index"] == index, "different reference release")
        results = join(results, previous["rows"])
        manifest = dict(manifest, reference_sha256=o.digest(reference.read_bytes()))
    report = dict(manifest=manifest, rows=results, **summarize(results))
    o.write(output / "summary.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "baseline", "unified", "correction", "quality", "reference"):
        p.add_argument("--" + name, type=Path, required=name in ("root", "output"))
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--count", type=int, default=24)
    a = p.parse_args()
    paths = {
        k: getattr(a, k) for k in ("baseline", "unified", "correction", "quality") if getattr(a, k)
    }
    check(
        set(paths) in ({"baseline"}, {"unified", "correction", "quality"}),
        "supply baseline alone or all three pipeline checkpoints",
    )
    os.umask(0o077)
    print(
        json.dumps(
            run(a.root, paths, a.output, a.workers, a.count, a.reference)["scores"], indent=2
        )
    )
