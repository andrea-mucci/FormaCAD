"""Compare checked solids on a common grid, with optional frozen Gen-26 replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np
import formacad.solvers.adapt_spline as adapt_spline_module
import formacad.solvers.adapt_field as adapt_field_module
import formacad.eval.section_benchmark as section_benchmark_module
import formacad.cli.section_demo as section_demo_module
import formacad.models.spatial_field as spatial_field_module
import formacad.cli.spatial_generation as spatial_generation_module
import formacad.data.profile_examples as profile_examples_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.sources as sources_module
import formacad.solvers.recovery as recovery_module
import formacad.inspect.topology as topology_module
from formacad.data.mesh_io import check, inspect, targets


def profile(mesh, low, span):
    # Use the same source frame and eight planes for every candidate, including
    # those whose reconstructed bounds are narrower than the observations.
    t = (mesh - low) / span
    lo, hi = t[:, :, 2].min(1), t[:, :, 2].max(1)
    u = (np.arange(128) + 0.5) / 128
    pairs = []
    for z in topology_module.HEIGHTS:
        y, x = loft_scores_module.intercepts(t[(lo <= z) & (hi > z)], z, u)
        events = np.zeros((128, 129), np.uint8)
        np.bitwise_xor.at(events, (y, np.searchsorted(u, x)), 1)
        pairs.append(
            topology_module.counts(np.bitwise_xor.accumulate(events[:, :128], axis=1).astype(bool))
        )
    return pairs


def verify_case(folder, project):
    """Reject inconsistent cached selections before reconstruction or scoring."""
    score = json.loads((folder / "score.json").read_text())
    decision = json.loads((folder / "decision.json").read_text())
    check(score["project"] == project, "changed replay order")
    check(score["choice"] == decision["candidate"], "changed replay selection")
    names = set(score["scores"]) - {"previous", "selected"}
    check(names == set(decision["genus"]), "changed replay candidates")
    check(("selected" in score["scores"]) == (score["choice"] is not None), "missing selection")


def worker(job):
    root, item, dest, weights, baseline, timeout = job
    if root:
        row, fp = item
        tri = profile_examples_module.triangles(root, row)
        check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
        project = row["project_id"]
    else:
        project = item
        tri = section_demo_module.fixture(item)
    if baseline:
        verify_case(baseline, project)
    decision, meshes = spatial_generation_module.generate(
        targets(tri)[1], weights, dest, baseline=baseline, timeout=timeout
    )
    genus = recovery_module.source_genus(tri)
    audit = loft_scores_module.compare(tri, meshes, 96) if meshes else {}
    low = tri.min((0, 1))
    span = tri.max((0, 1)) - low
    truth = profile(tri, low, span)
    scores = {
        k: dict(
            iou=v["iou"],
            same_genus=decision["genus"][k] == genus,
            sections=section_benchmark_module.profile(truth, profile(meshes[k], low, span)),
        )
        for k, v in audit.items()
    }
    for name, key in [
        ("previous", "previous"),
        ("overlap_only", "overlap_only"),
        ("selected", "candidate"),
    ]:
        if decision[key]:
            scores[name] = scores[decision[key]]
    row = dict(
        project=project,
        genus=genus,
        scores=scores,
        choice=decision["candidate"],
        warning=decision["topology_disagreement"],
    )
    sources_module.write(dest / "score.json", row)
    return row


def summarize(rows):
    check(rows, "empty evaluation")
    methods = {}
    for k in ("previous", "fine", "overlap_only", "selected"):
        valid = [r["scores"][k] for r in rows if k in r["scores"]]
        total = sum(v["iou"] for v in valid)
        methods[k] = dict(
            valid=len(valid),
            same_genus=sum(v["same_genus"] for v in valid),
            exact_profiles=sum(v["sections"] == 8 for v in valid),
            matched_sections=sum(v["sections"] for v in valid),
            mean_all=total / len(rows),
            mean_valid=total / len(valid) if valid else None,
        )
    return dict(
        projects=len(rows),
        methods=methods,
        warnings=sum(r["warning"] for r in rows),
        fine_selected=sum(r["choice"] == "fine" for r in rows),
    )


def run(args):
    root = args.root
    weights = args.attention, args.spline, args.field26, args.field27
    if root:
        adapt_spline_module.check_release(args.attention, root)
        adapt_field_module.check_release(args.field26, root)
        spatial_field_module.check_release(args.field27, root)
    items = (
        section_benchmark_module.release(root, per_project=True)
        if root
        else list(section_demo_module.NAMES)
    )
    index = sources_module.digest((root / "bounded/index.jsonl").read_bytes()) if root else None
    hashes = [sources_module.digest(w.read_bytes()) for w in weights]
    if args.baseline:
        prior = json.loads((args.baseline / "manifest.json").read_text())
        check(
            prior["index"] == index and prior["weights"] == hashes[:3],
            "changed replay cohort or weights",
        )
    args.output.mkdir(parents=True)
    sources_module.write(
        args.output / "manifest.json",
        dict(
            index=index,
            weights=hashes,
            replayed=bool(args.baseline),
            loft_timeout=None if args.baseline else args.loft_timeout,
        ),
    )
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
            )
        )
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        report = summarize(list(pool.map(worker, jobs, chunksize=3)))
    sources_module.write(args.output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    spatial_generation_module.arguments(parser)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--workers", type=int, default=1)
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
        "demo23": "section_demo_module",
        "field27": "spatial_field_module",
        "generate27": "spatial_generation_module",
        "learn18_data": "profile_examples_module",
        "scan": "loft_scores_module",
        "o": "sources_module",
        "recovery23": "recovery_module",
        "topology23": "topology_module",
    },
)
