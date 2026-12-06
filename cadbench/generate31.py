"""Retry abstentions with editable profiles and curved ribbons, checking registered views."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi

from . import (
    generate28,
    generate29,
    generate30,
    observations23,
    loft19_eval,
    repair29,
    organic16 as o,
    profile31,
    ribbon31,
    segment31,
    tube30,
    tube30_step,
)
from .organic16_mesh import check, depth_views


def intermediate_plane(points, normals, extrusion=None):
    """Flag a possible pocket or step between two large, opposed flat faces."""
    p, n = map(lambda v: np.asarray(v, float), (points, normals))
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    _, ids, counts = np.unique(n.round(4), axis=0, return_index=True, return_counts=True)
    for axis in n[ids[counts >= max(16, len(p) * 0.03)]]:
        if extrusion is not None and abs(axis @ extrusion) < 0.999:
            continue
        height = p @ axis
        span = np.ptp(height)
        if span <= 0:
            continue
        z = (height - height.min()) / span
        dot = n @ axis
        parallel = dot > 1 - 1e-7
        if (parallel & (z > 0.999)).sum() < 16 or ((dot < -1 + 1e-7) & (z < 0.001)).sum() < 16:
            continue
        middle = np.sort(z[parallel & (z > 0.01) & (z < 0.99)])
        if len(middle) >= 4 and np.any(middle[3:] - middle[:-3] < 0.0001):
            return True
    return False


def openings(mask, other):
    """Count enclosed gaps of at least eight pixels that were mostly filled."""
    holes = ndi.binary_fill_holes(mask) & ~mask
    labels, count = ndi.label(holes)
    area = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    filled = np.bincount(labels[other], minlength=count + 1)[1:]
    return int(((area >= 8) & (filled > area * 0.75)).sum())


def views(arrays, tri):
    _, _, _, center, span = observations23.frame(arrays)
    depth, mask, _ = depth_views(
        tri, dict(center_mm=center, extent_mm=[float(arrays["pitch_mm"]) * 62] * 3)
    )
    rows = []
    for axis, (a, b) in enumerate(zip(arrays["mask"], mask, strict=True)):
        common = a & b
        check(common.any(), "no shared silhouette")
        error = abs(depth[axis][common] - arrays["depth_mm"][axis][common]) / span[axis]
        rows.append(
            dict(
                iou=float(common.sum() / (a | b).sum()),
                mean_depth_error=float(error.mean()),
                changed_openings=openings(a, b) + openings(b, a),
            )
        )
    return dict(
        views=rows,
        accepted=all(
            v["iou"] >= 0.75 and v["mean_depth_error"] <= 0.12 and not v["changed_openings"]
            for v in rows
        ),
    )


def review(arrays, path):
    """An advisory check for existing solids. Never overwrite or promote a candidate."""
    try:
        tri = loft19_eval.triangles(repair29.reopen(path))
        return views(arrays, tri)
    except (ValueError, RuntimeError) as exc:
        return dict(accepted=False, reason=str(exc))


def rebuild(recipe, path):
    for module in (profile31, ribbon31):
        if recipe.get("schema") == module.SCHEMA:
            return module.export(recipe, path)
    if recipe.get("schema") == tube30.SCHEMA:
        return tube30_step.export(recipe, path)
    return generate29.rebuild(recipe, path)


def recover(arrays, folder, model=None):
    observations23.frame(arrays)
    p, n = arrays["points_mm"], arrays["normals"]
    probs = None if model is None else segment31.planar(model, p, n)
    report = dict(candidate=None, action="request_more_observations", attempts={})
    possible_floor = intermediate_plane(p, n)
    reason = "possible pocket or step between opposing faces"
    if probs is not None:
        labels = segment31.regions(p, n, probs)
        report["planar_regions"] = int(labels.max() + 1)
    for name, method, args in (
        ("profile", profile31.recover, (probs,)),
        ("ribbon", ribbon31.recover, ()),
    ):
        if name == "ribbon" and possible_floor:
            report["reason"] = reason
            report["attempts"][name] = dict(candidate=None, reason=reason)
            continue
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            detail, tri = method(arrays, stage, *args)
            report["attempts"][name] = detail
            if tri is None:
                continue
            if name == "profile" and possible_floor:
                axis = generate28.read(stage / "recipe.json")["axes"][2]
                if intermediate_plane(p, n, axis):
                    detail["candidate"] = None
                    detail["reason"] = reason
                    detail["action"] = "request_more_observations"
                    continue
            try:
                audit = views(arrays, tri)
            except ValueError as exc:
                audit = dict(accepted=False, reason=str(exc))
            detail["projection"] = audit
            if not audit["accepted"]:
                continue
            for f in ("part.step", "recipe.json"):
                os.link(stage / f, folder / f)
            report.update(candidate=name, action="review", tunnels=detail["tunnels"])
            return report, tri
    return report, None


def generate(arrays, output, model=None, *, upstream=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), "choose fresh output")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        if upstream is None:
            stage.mkdir()
            prior = None
        else:
            prior = generate30.generate(arrays, output=stage, **upstream)
        if prior and prior["candidate"]:
            report = dict(prior, projection_review=review(arrays, stage / "part.step"))
        else:
            report, _ = recover(arrays, stage, model)
            if prior:
                report["gen30"] = prior
        o.write(stage / "decision.json", report)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    edit = sub.add_parser("rebuild")
    edit.add_argument("recipe", type=Path)
    edit.add_argument("output", type=Path)
    for name in ("generate", "recover"):
        cmd = sub.add_parser(name)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("--segment", type=Path)
        if name == "generate":
            generate28.arguments(cmd)
            cmd.add_argument("--tube", type=Path, required=True)
            cmd.add_argument("--ranker", type=Path)
            cmd.add_argument("--no-preview", action="store_true")
        else:
            cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "rebuild":
        rebuild(generate28.read(args.recipe), args.output)
        return
    upstream = None
    if args.command == "generate":
        upstream = dict(
            net=tube30.load(args.tube),
            weights=generate28.weights(args),
            timeout=args.loft_timeout,
            curve_timeout=args.curve_timeout,
            preview=not args.no_preview,
            ranker=args.ranker,
        )
    model = segment31.load(args.segment) if args.segment else None
    print(
        json.dumps(
            generate(generate30.observations(args.input), args.output, model, upstream=upstream),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
