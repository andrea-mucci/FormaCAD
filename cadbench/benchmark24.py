"""Paired CAD benchmark. Keep real scores, checkpoints and all case files private."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

from . import benchmark23, demo23, generate24, learn18_data, loft19_eval as scan, organic16 as o
from . import recovery23, recovery24, topology23
from .organic16_mesh import check, inspect, targets


def full(tri, dest, cache=None):
    decision, meshes = recovery24.recover(tri, dest, cache)
    old = {k: v for k, v in meshes.items() if k != "smooth"}
    audit = scan.compare(tri, old, 96) if old else {}
    if "smooth" in meshes:
        audit.update(scan.compare(tri, {"smooth": meshes["smooth"]}, 96))
    scores = {}
    for k, name in [
        ("previous", decision["previous"]),
        ("combined", decision["candidate"]),
        ("smooth", "smooth"),
    ]:
        scores[k] = audit.get(name, {}).get("iou")
    return dict(decision=decision, audit=audit, scores=scores)


def sparse(tri, dest, weights):
    from . import unified24, observations23

    _, arrays = targets(tri)
    model = unified24.load(weights)
    profile = np.asarray(unified24.predict_registered(model, arrays)).tolist()
    points, normals, views, _, _ = observations23.frame(arrays)
    direct = [topology23.counts(m) for m in topology23.point_masks(points, normals)]
    depth = [topology23.counts(m) for m in topology23.view_masks(views)]
    rows, meshes, reuse = {}, {}, {}
    for name, pred in [("points", None), ("direct", direct), ("guided", profile)]:
        row, mesh = generate24.generate(arrays, pred, dest / name, reuse=reuse)
        rows[name] = row
        if mesh is not None:
            meshes[name] = mesh
    # Only the scorer gets access to source geometry after the predictions are frozen.
    truth = topology23.reference(tri)
    genus = recovery23.source_genus(tri)
    audit = {k: scan.compare(tri, {k: v}, 96)[k] for k, v in meshes.items()}
    for k in meshes:
        rows[k]["same_genus"] = rows[k]["genus"] == genus
        rows[k]["matched_sections"] = benchmark23.profile(truth, rows[k]["decoded"])
    return dict(
        decision=rows,
        audit=audit,
        correct_sections=benchmark23.profile(truth, profile),
        direct_sections=benchmark23.profile(truth, direct),
        depth_sections=benchmark23.profile(truth, depth),
        scores={k: audit.get(k, {}).get("iou") for k in rows},
    )


def summarize(rows):
    n = len(rows)
    check(n and len({r["project"] for r in rows}) == n, "need distinct projects")
    result = dict(projects=n, methods={})
    for k in rows[0]["scores"]:
        values = [r["scores"][k] for r in rows if r["scores"][k] is not None]
        result["methods"][k] = dict(
            scored=len(values),
            all_mean=sum(values) / n,
            scored_mean=sum(values) / len(values) if values else None,
        )
    if "correct_sections" in rows[0]:
        result.update(
            correct_sections=sum(r["correct_sections"] for r in rows),
            sections=8 * n,
            direct_sections=sum(r["direct_sections"] for r in rows),
            depth_sections=sum(r["depth_sections"] for r in rows),
            exact_profiles=sum(r["correct_sections"] == 8 for r in rows),
        )
        for k, v in result["methods"].items():
            v.update(
                same_genus=sum(r["decision"][k].get("same_genus", False) for r in rows),
                decoded_exact=sum(r["decision"][k].get("matched_sections") == 8 for r in rows),
            )
        a, b = "points", "guided"
    else:
        a, b = "previous", "combined"
    delta = np.asarray([(r["scores"][b] or 0) - (r["scores"][a] or 0) for r in rows])
    sample = np.random.default_rng(24).choice(delta, (20000, n)).mean(1)
    result["paired"] = dict(
        change=b + " minus " + a,
        mean=float(delta.mean()),
        interval95=np.quantile(sample, [0.025, 0.975]).tolist(),
    )
    return result


def worker(job):
    root, item, dest, weights, cache = job
    if root:
        row, fp = item
        project = row["project_id"]
        tri = learn18_data.triangles(root, row)
        check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
    else:
        project = item
        tri = demo23.fixture(item)
    if cache:
        check(
            json.loads((cache / "score.json").read_text())["project"] == project,
            "changed cache identity",
        )
    result = sparse(tri, dest, weights) if weights else full(tri, dest, cache)
    result["project"] = project
    o.write(dest / "score.json", result)
    return result


def run(output, root=None, weights=None, baseline=None, workers=1):
    check(not baseline or (root and not weights), "baseline replay only supports full real meshes")
    items = benchmark23.release(root, per_project=True) if root else list(demo23.NAMES)
    cache = {}
    if baseline:
        for f in baseline.glob("case-*/score.json"):
            key = json.loads(f.read_text())["project"]
            check(key not in cache, "duplicate cached project")
            cache[key] = f.parent
        check(set(cache) == {r["project_id"] for r, _ in items}, "incomplete baseline")
    output.mkdir(parents=True)
    o.write(
        output / "manifest.json",
        dict(
            index=o.digest((root / "bounded/index.jsonl").read_bytes()) if root else None,
            weights=o.digest(weights.read_bytes()) if weights else None,
            replayed=bool(cache),
            scope="registered observations" if weights else "full mesh",
            projects=len(items),
        ),
    )
    jobs = [
        (
            root,
            item,
            output / (f"case-{i:03}" if root else item),
            weights,
            cache[item[0]["project_id"]] if cache else None,
        )
        for i, item in enumerate(items)
    ]
    rows = []
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        for row in pool.map(worker, jobs, chunksize=4):
            rows.append(row)
            print(len(rows), "of", len(items), flush=True)
    result = summarize(rows)
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--root",
        type=Path,
        help="Reviewed evaluation release. Default uses four synthetic examples.",
    )
    p.add_argument(
        "--weights", type=Path, help="Run registered generation instead of full recovery"
    )
    p.add_argument(
        "--baseline", type=Path, help="Optional trusted Gen-23 results for these projects"
    )
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    os.umask(0o077)
    print(run(**vars(p.parse_args())))
