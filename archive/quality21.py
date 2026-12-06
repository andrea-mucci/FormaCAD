"""Estimate overlap from observed geometry, rank reopened candidates and request better input."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from scipy.spatial import cKDTree
import torch

from . import generate20, geometry21, loft19, loft19_eval as scan, organic16 as o
from .learn18_geometry import sample
from .organic16_mesh import check, depth_views

SCHEMA = "formacad.private.quality21.v1"
THRESHOLD = 0.65
FIELDS = (
    "observed_mean",
    "observed_p95",
    "predicted_mean",
    "predicted_p95",
    "normal_disagreement",
    "silhouette_error",
    "depth_mean",
    "depth_p95",
    "extent_error",
)
MODES = {
    "raw": ("points", "views"),
    "unoriented": ("points", "views"),
    "small": ("points", "views"),
    "points": ("points",),
    "views": ("views",),
    "large": ("points", "views"),
    "previous": ("points", "views"),
}


def features(arrays, t):
    """Compare a candidate in the observation frame without consulting a source solid."""
    p = np.asarray(arrays["points_mm"], float)
    normals = np.asarray(arrays["normals"], float)
    d = np.asarray(arrays["depth_mm"], float)
    mask = np.asarray(arrays["mask"])
    center = np.asarray(arrays["center_mm"], float)
    scale = 62 * float(arrays["pitch_mm"])
    check(
        p.ndim == 2
        and p.shape[1] == 3
        and 16 <= len(p) <= 65536
        and normals.shape == p.shape
        and np.isfinite(p).all()
        and np.allclose(np.linalg.norm(normals, axis=1), 1, atol=0.01),
        "registered points and unit normals required",
    )
    check(
        mask.shape == d.shape == (3, 64, 64)
        and mask.dtype == bool
        and mask.any((1, 2)).all()
        and np.isfinite(d[mask]).all()
        and center.shape == (3,)
        and np.isfinite(center).all()
        and 0 < scale < 1e6,
        "invalid registered depth maps",
    )
    q = sample(t, np.random.default_rng(21), 8192)
    a, i = cKDTree(q[:, :3]).query(p)
    b, _ = cKDTree(p).query(q[:, :3])
    alignment = np.einsum("ij,ij->i", normals, q[i, 3:6])
    depth, visible, _ = depth_views(t, dict(center_mm=center, extent_mm=[scale] * 3))
    common = visible & mask
    check(common.any(), "no overlapping views")
    err = np.abs(depth[common] - d[common]) / scale
    values = [
        a.mean() / scale,
        np.quantile(a, 0.95) / scale,
        b.mean() / scale,
        np.quantile(b, 0.95) / scale,
        np.mean(alignment < 0),
        1 - common.sum() / (visible | mask).sum(),
        err.mean(),
        np.quantile(err, 0.95),
        np.linalg.norm(np.ptp(t.reshape(-1, 3), axis=0) - np.ptp(p, axis=0)) / scale,
    ]
    check(np.isfinite(values).all(), "invalid residuals")
    return np.asarray(values).tolist()


def fit(rows):
    # Give each project the same total influence, including projects with multiple variants.
    from collections import Counter

    good = [r for r in rows if "features" in r and "iou" in r]
    counts = Counter(r["project"] for r in good)
    check(len(counts) >= 2, "need multiple training projects")
    weights = np.array([1 / counts[r["project"]] for r in good])
    x = np.log1p(100 * np.array([r["features"] for r in good]))
    y = np.array([r["iou"] for r in good])
    check(
        x.shape == (len(y), len(FIELDS)) and np.isfinite(x).all() and np.all((0 <= y) & (y <= 1)),
        "invalid quality labels",
    )
    mean = np.average(x, axis=0, weights=weights)
    scale = np.maximum(0.05, np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights)))
    z = (x - mean) / scale
    offset = float(np.average(y, weights=weights))
    # Nonnegative penalties enforce decreasing quality for larger errors.
    from scipy.optimize import nnls

    w = np.sqrt(weights)
    coef, _ = nnls(
        np.vstack((z * w[:, None], np.eye(len(FIELDS)))),
        np.r_[(offset - y) * w, np.zeros(len(FIELDS))],
    )
    return dict(
        schema=SCHEMA,
        fields=list(FIELDS),
        center=mean.tolist(),
        scale=scale.tolist(),
        penalty=coef.tolist(),
        offset=offset,
        projects=len(counts),
        examples=len(good),
    )


def estimate(model, values):
    check(
        model["schema"] == SCHEMA and model["fields"] == list(FIELDS), "incompatible quality model"
    )
    v = np.asarray(values)
    check(
        v.shape == (len(FIELDS),) and np.isfinite(v).all() and np.all(v >= 0), "invalid residuals"
    )
    z = (np.log1p(100 * v) - model["center"]) / model["scale"]
    score = float(model["offset"] - z @ model["penalty"])
    check(np.isfinite(score), "invalid estimate")
    return float(np.clip(score, 0, 1))


def choose(model, rows, threshold=THRESHOLD):
    check(0 <= threshold <= 1, "invalid review threshold")
    scores = {r["name"]: estimate(model, r["features"]) for r in rows if "features" in r}
    key = max(scores, key=scores.get) if scores else None
    ready = key is not None and scores[key] >= threshold
    return dict(
        action="propose" if ready else "ask",
        candidate=key,
        estimated_iou=scores,
        threshold=threshold,
        review_required=True,
        question=None
        if ready
        else "Can you provide the original mesh or a clearer upright scan showing the openings and floor?",
        scope="Estimated material overlap from surface discrepancies. This score is not a probability or a print check.",
    )


def load_models(paths):
    return {k: (generate20 if k == "previous" else geometry21).load(v) for k, v in paths.items()}


def propose(models, arrays, name):
    key = "small" if name in ("points", "views", "raw", "unoriented") else name
    module = generate20 if key == "previous" else geometry21
    if name == "unoriented":
        arrays = {k: v for k, v in arrays.items() if k != "normals"}
    options = {"refine": False} if name == "raw" else {}
    recipe, report = module.generate(models[key], arrays, modalities=MODES[name], **options)
    return recipe, report["operation"]


def inspect_candidate(recipe, folder):
    loft19.export(recipe, folder)
    shape = cq.importers.importStep(str(folder / "part.step")).val()
    check(recipe["source"]["local_order"] == [0, 1, 2], "expected upright frame")
    return scan.triangles(shape) + np.asarray(recipe["source"]["origin_in_permuted_mm"])


def candidates(models, arrays, truth=None, resolution=96, names=None):
    results = []
    recipes = {}
    for name in MODES if names is None else names:
        if name in ("large", "previous") and name not in models:
            continue
        row = dict(name=name)
        results.append(row)
        try:
            r, op = propose(models, arrays, name)
            with tempfile.TemporaryDirectory() as tmp:
                t = inspect_candidate(r, Path(tmp) / "cad")
            row.update(operation=op, step_reopened=True)
            row["features"] = features(arrays, t)
            recipes[name] = r
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            row["failure"] = str(exc)[:240]
            continue
        # Truth is available only to the offline scorer. Never feed it to choose().
        if truth is not None:
            row.update(scan.compare(truth, {"prediction": t}, resolution)["prediction"])
    return results, recipes


def digest_paths(paths):
    return {k: o.digest(Path(v).read_bytes()) for k, v in paths.items()}


def run(source, quality, paths, output, native=False, threshold=THRESHOLD):
    model = json.loads(quality.read_text(), object_pairs_hook=o.unique)
    check(
        digest_paths(paths) == model["checkpoints"],
        "supply the exact generator checkpoints used for fitting",
    )
    with np.load(source, allow_pickle=False) as arrays:
        rows, recipes = candidates(load_models(paths), dict(arrays))
    result = choose(model, rows, threshold)
    result["candidates"] = rows
    check(not output.exists(), "choose a fresh output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        if result["action"] == "propose":
            loft19.export(recipes[result["candidate"]], stage, native)
        else:
            stage.mkdir()
        o.write(stage / "decision.json", result)
        stage.rename(output)
    return result


def arguments(parser):
    parser.add_argument("--small", type=Path, required=True)
    for name in ("large", "previous"):
        parser.add_argument("--" + name, type=Path)


def paths(args):
    return {
        k: getattr(args, k) for k in ("small", "large", "previous") if getattr(args, k) is not None
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("source", type=Path)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(args.source, args.quality, paths(args), args.output, args.native, args.threshold),
            indent=2,
        )
    )
