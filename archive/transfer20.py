"""Frozen synthetic-to-real CAD transfer on an evaluation-only mesh release."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
import torch

from . import generate20, learn18_data, loft19, loft19_eval as score, organic16 as o
from .organic16_mesh import check, targets
from .unified19_external import release

MODES = (("points",), ("views",), ("points", "views"))


def select(rows, count):
    check(1 <= count <= 256, "invalid sample size")
    projects = set()
    families = set()
    keys = []
    for k in sorted(rows, key=lambda k: o.digest(("transfer20:" + k).encode())):
        r = rows[k]
        if r["family_id"] in families or r["project_id"] in projects:
            continue
        families.add(r["family_id"])
        projects.add(r["project_id"])
        keys.append(k)
        if len(keys) == count:
            break
    check(len(keys) == count, "insufficient distinct groups")
    return keys


def measure(model, tri, arrays, mode, directory):
    recipe, prediction = generate20.generate(model, arrays, modalities=mode)
    loft19.export(recipe, directory)
    recovered = cq.importers.importStep(str(directory / "part.step")).val()
    metrics = score.compare(
        score.source_frame(tri, recipe), {"step": score.triangles(recovered)}, 96
    )["step"]
    return dict(operation=prediction["operation"], step_reopened=True, **metrics)


def summarize(results):
    check(results, "empty evaluation")
    summary = {}
    for modes in MODES:
        key = "+".join(modes)
        values = [row[key].get("iou", 0.0) for row in results]
        summary[key] = dict(
            attempted=len(results),
            scored=sum("iou" in row[key] for row in results),
            median_iou=float(np.median(values)),
            mean_iou=float(np.mean(values)),
            at_least_half=sum(v >= 0.5 for v in values),
        )
    return summary


def run(root, weights, count, output):
    rows, fp = release(root)
    model = generate20.load(weights)
    results = []
    for k in select(rows, count):
        tri = learn18_data.triangles(root, rows[k])
        meta, arrays = targets(tri)
        check(meta["normalized_sha256"] == fp[k], "changed geometry")
        record = dict(asset_id=k)
        with tempfile.TemporaryDirectory() as tmp:
            for mode in MODES:
                key = "+".join(mode)
                try:
                    record[key] = measure(model, tri, arrays, mode, Path(tmp) / key)
                except (ValueError, RuntimeError) as err:
                    record[key] = dict(failure=str(err)[:300])
        results.append(record)
    result = dict(
        weights_sha256=o.digest(weights.read_bytes()),
        inventory_sha256=o.digest((root / "inventory.jsonl").read_bytes()),
        scope="Hash-selected distinct project and family labels. Original orientation, no text or mesh fitting. Reopened STEP versus source on a 96 by 96 scanline grid. Failed predictions score zero. No independent creator or printability claim.",
        summary=summarize(results),
        rows=results,
    )
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return result["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
