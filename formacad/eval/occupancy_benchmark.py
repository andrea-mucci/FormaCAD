"""Paired editable CAD evaluation. Resume only completed, integrity-checked cases."""

from formacad._modules import implementation
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

import formacad.solvers.adapt_spline as adapt_spline_module
import formacad.solvers.adapt_field as adapt_field_module
import formacad.eval.section_benchmark as section_benchmark_module
import formacad.eval.spatial_benchmark as spatial_benchmark_module
import formacad.models.spatial_field as spatial_field_module
import formacad.models.occupancy as occupancy_module
import formacad.cli.occupancy_generation as occupancy_generation_module
import formacad.kernel.grid as grid_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.sources as sources_module
import formacad.solvers.recovery as recovery_module
from formacad.cli.occupancy_generation import read
from formacad.data.mesh_io import check, targets


def digest(path):
    return sources_module.digest(path.read_bytes())


def inventory(folder):
    return {
        str(f.relative_to(folder)): digest(f)
        for f in sorted(folder.rglob("*"))
        if f.is_file() and f != folder / "complete.json"
    }


def verify_baseline(folder, project):
    score = read(folder / "score.json")
    prior = read(folder / "decision.json")
    check(score["project"] == project, "changed replay order")
    check(score["choice"] == prior["candidate"], "changed replay selection")
    names = set(score["scores"]) - {"previous", "selected", "overlap_only"}
    check(names == set(prior["genus"]), "changed replay candidates")
    check(
        score["scores"].get("selected") == score["scores"].get(score["choice"]),
        "inconsistent selection",
    )


def evaluate(project, tri, decision, meshes):
    # Only this scoring stage sees the reference after the observations were made.
    genus = recovery_module.source_genus(tri)
    low = tri.min((0, 1))
    span = tri.max((0, 1)) - low
    truth = spatial_benchmark_module.profile(tri, low, span)
    audit = loft_scores_module.compare(tri, meshes, 96) if meshes else {}
    scores = {
        k: dict(
            iou=v["iou"],
            same_genus=decision["genus"][k] == genus,
            sections=section_benchmark_module.profile(
                truth, spatial_benchmark_module.profile(meshes[k], low, span)
            ),
        )
        for k, v in audit.items()
    }
    for name, key in [
        ("previous", "previous"),
        ("overlap_only", "overlap_only"),
        ("selected", "candidate"),
    ]:
        if decision[key] is not None:
            scores[name] = scores[decision[key]]
    return dict(
        project=project,
        genus=genus,
        scores=scores,
        choice=decision["candidate"],
        warning=decision["topology_disagreement"],
        previous=decision["previous"],
    )


def worker(job):
    root, item, dest, weights, baseline, timeout, curve_timeout = job
    torch.set_num_threads(1)
    project, tri = grid_module.source(root, item)
    if baseline:
        verify_baseline(baseline, project)
    source_hash = (
        sources_module.digest(json.dumps(inventory(baseline), sort_keys=True).encode())
        if baseline
        else None
    )
    if dest.exists():
        saved = read(dest / "complete.json")
        check(saved == dict(baseline=source_hash, files=inventory(dest)), "changed completed case")
        row = read(dest / "score.json")
        check(row["project"] == project, "changed project order")
        return row
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "case"
        decision, meshes, _ = occupancy_generation_module.generate(
            targets(tri)[1],
            weights,
            stage,
            baseline=baseline,
            timeout=timeout,
            curve_timeout=curve_timeout,
        )
        row = evaluate(project, tri, decision, meshes)
        sources_module.write(stage / "score.json", row)
        sources_module.write(
            stage / "complete.json", dict(baseline=source_hash, files=inventory(stage))
        )
        stage.rename(dest)
    return row


def summarize(rows):
    check(rows, "empty evaluation")
    methods = {}
    for name in ("previous", "curved", "overlap_only", "selected"):
        valid = [r["scores"][name] for r in rows if name in r["scores"]]
        total = sum(v["iou"] for v in valid)
        methods[name] = dict(
            valid=len(valid),
            same_genus=sum(v["same_genus"] for v in valid),
            exact_profiles=sum(v["sections"] == 8 for v in valid),
            matched_sections=sum(v["sections"] for v in valid),
            mean_all=total / len(rows),
            mean_valid=total / len(valid) if valid else None,
        )
    paired = [
        (r["scores"]["previous"], r["scores"]["selected"])
        for r in rows
        if {"previous", "selected"} <= r["scores"].keys()
    ]
    return dict(
        projects=len(rows),
        methods=methods,
        warnings=sum(r["warning"] for r in rows),
        curved_selected=sum(r["choice"] == "curved" for r in rows),
        paired=dict(
            returned=len(paired),
            gained_genus=sum(not a["same_genus"] and b["same_genus"] for a, b in paired),
            lost_genus=sum(a["same_genus"] and not b["same_genus"] for a, b in paired),
            mean_iou_change=float(np.mean([b["iou"] - a["iou"] for a, b in paired]))
            if paired
            else None,
        ),
    )


def run(args):
    root = args.root
    weights = occupancy_generation_module.weights(args)
    if root:
        for module, w in zip(
            (adapt_spline_module, adapt_field_module, spatial_field_module, occupancy_module),
            (weights[0], *weights[2:]),
            strict=True,
        ):
            module.check_release(w, root)
    items = grid_module.cohort(root)
    index = digest(root / "bounded/index.jsonl") if root else None
    hashes = list(map(digest, weights))
    if args.baseline:
        prior = read(args.baseline / "manifest.json")
        check(
            prior["index"] == index and prior["weights"] == hashes[:4],
            "changed replay cohort or weights",
        )
    # Invalidate partial runs after a change to the predictor, CAD builder or scorer.
    modules = (
        "benchmark28",
        "generate28",
        "grid28",
        "field28",
        "geometry28",
        "loft26",
        "isolated26",
    )
    manifest = dict(
        implementation={k: digest(implementation(k)) for k in modules},
        schema="formacad.benchmark28.v1",
        index=index,
        weights=hashes,
        replayed=bool(args.baseline),
        loft_timeout=None if args.baseline else args.loft_timeout,
        curve_timeout=args.curve_timeout,
    )
    path = args.output / "manifest.json"
    if args.resume:
        check(read(path) == manifest, "changed run configuration")
    else:
        args.output.mkdir(parents=True)
        sources_module.write(path, manifest)
    jobs = []
    for i, item in enumerate(items):
        key = f"case-{i:03}" if root else item
        jobs.append(
            (
                root,
                item,
                args.output / key,
                weights,
                args.baseline / key if args.baseline else None,
                args.loft_timeout,
                args.curve_timeout,
            )
        )
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for row in pool.map(worker, jobs):
            rows.append(row)
            print(len(rows), len(items), flush=True)
    report = summarize(rows)
    pending = args.output / "summary.tmp"
    sources_module.write(pending, report)
    pending.replace(args.output / "summary.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    occupancy_generation_module.arguments(parser)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    os.umask(0o077)
    print(run(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "adapt25": "adapt_spline_module",
        "adapt26": "adapt_field_module",
        "benchmark23": "section_benchmark_module",
        "benchmark27": "spatial_benchmark_module",
        "field27": "spatial_field_module",
        "field28": "occupancy_module",
        "generate28": "occupancy_generation_module",
        "grid28": "grid_module",
        "scan": "loft_scores_module",
        "o": "sources_module",
        "recovery23": "recovery_module",
    },
)
