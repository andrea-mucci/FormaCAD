"""Evaluate a frozen workflow on a complete, reviewed, evaluation-only release."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

from . import learn18_data, loft19_eval, organic16 as o, recovery23
from .organic16_mesh import check, inspect


def release(root, *, per_project=False):
    rows = o.inventory(root / "inventory.jsonl")
    summary = json.loads((root / "bounded/summary.json").read_text())
    check(summary["inventory_sha256"] == o.digest_lines(rows), "changed inventory")
    records = []
    for line in (root / "bounded/index.jsonl").read_text().splitlines():
        d = json.loads(line, object_pairs_hook=o.unique)
        r = rows[d["asset_id"]]
        check(
            r == d["provenance"]
            and r["split"] == "test"
            and r.get("intended_use") == "evaluation_only"
            and r["status"] == "reviewed"
            and r["rights"].get("local_evaluation") == "allow",
            "expected reviewed test assets",
        )
        records.append((r, d["mesh"]["normalized_sha256"]))
    n = len(records)
    check(
        n
        and n
        == summary["accepted"]
        == len(rows)
        == len({r["asset_id"] for r, _ in records})
        == len({fp for _, fp in records}),
        "need complete distinct projects and meshes",
    )
    if per_project:
        # Select by identity before opening geometry or computing any score.
        first = {}
        for item in sorted(records, key=lambda x: o.digest(x[0]["asset_id"].encode())):
            first.setdefault(item[0]["project_id"], item)
        return list(first.values())
    check(len({r["project_id"] for r, _ in records}) == n, "need distinct projects")
    return records


def profile(actual, predicted):
    a, b = map(np.asarray, (actual, predicted))
    check(a.shape == b.shape == (8, 2), "expected eight section pairs")
    return int((a == b).all(axis=1).sum())


def worker(job):
    root, (r, fp), dest, weights = job
    tri = learn18_data.triangles(root, r)
    check(inspect(tri)[0]["normalized_sha256"] == fp, "changed geometry")
    row = dict(project=r["project_id"])
    if weights:
        from . import topology23 as t, observations23
        from .organic16_mesh import targets

        model = t.load(weights)
        predicted = t.predict_all(model, tri)
        sparse = observations23.predict(model, targets(tri)[1])
        predicted["registered"] = t.unpack(sparse["network"][0].numpy())
        predicted["modal"] = t.baseline(weights)
        truth = t.reference(tri)
        row.update({k: profile(truth, v) for k, v in predicted.items()})
        dest.mkdir()
    else:
        decision, meshes = recovery23.recover(tri, dest)
        scores = loft19_eval.compare(tri, meshes, 96) if meshes else {}
        row.update(decision=decision, audit=scores)
    o.write(dest / "score.json", row)
    return row


def summarize(rows):
    n = len(rows)
    check(n and len({r["project"] for r in rows}) == n, "expected distinct projects")
    if "network" in rows[0]:
        return {
            k: dict(
                correct_sections=sum(r[k] for r in rows),
                sections=n * 8,
                exact_profiles=sum(r[k] == 8 for r in rows),
                projects=n,
            )
            for k in rows[0]
            if k != "project"
        }
    result = {}
    for method in ("loft", "layers", "selected"):
        values = []
        match = 0
        for r in rows:
            d = r["decision"]
            name = d["candidate"] if method == "selected" else method
            if name in r["audit"]:
                values.append(r["audit"][name]["iou"])
                match += int(d["candidates"][name]["genus"] == d["source_genus"])
        result[method] = dict(
            projects=n,
            scored=len(values),
            same_genus=match,
            all_mean=sum(values) / n,
            scored_mean=sum(values) / len(values) if values else None,
        )
    return result


def run(root, output, weights=None, workers=1):
    records = release(root)
    output.mkdir(parents=True)
    o.write(
        output / "manifest.json",
        dict(
            index=o.digest((root / "bounded/index.jsonl").read_bytes()),
            weights=o.digest(weights.read_bytes()) if weights else None,
            mode="section prediction" if weights else "full mesh",
            projects=len(records),
        ),
    )
    jobs = [(root, record, output / f"case-{i:03}", weights) for i, record in enumerate(records)]
    rows = []
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        max_tasks_per_child=None if weights else 1,
    ) as pool:
        for row in pool.map(worker, jobs):
            rows.append(row)
            print(len(rows), "of", len(jobs), flush=True)
    result = summarize(rows)
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path, help="Score neural and modal profiles instead of CAD")
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    os.umask(0o077)
    print(run(**vars(p.parse_args())))
