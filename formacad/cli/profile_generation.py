"""Retry abstentions with editable profiles and curved ribbons, checking registered views."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi

import formacad.cli.occupancy_generation as occupancy_generation_module
import formacad.cli.channel_generation as channel_generation_module
import formacad.cli.tube_generation as tube_generation_module
import formacad.data.observations as observations_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.data.sources as sources_module
import formacad.solvers.profile as profile_module
import formacad.kernel.ribbon as ribbon_module
import formacad.models.segmentation as segmentation_module
import formacad.kernel.tube as tube_module
import formacad.kernel.tube_step as tube_step_module
from formacad.data.mesh_io import check, depth_views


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
    _, _, _, center, span = observations_module.frame(arrays)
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
        tri = loft_scores_module.triangles(channel_repair_module.reopen(path))
        return views(arrays, tri)
    except (ValueError, RuntimeError) as exc:
        return dict(accepted=False, reason=str(exc))


def rebuild(recipe, path):
    for module in (profile_module, ribbon_module):
        if recipe.get("schema") == module.SCHEMA:
            return module.export(recipe, path)
    if recipe.get("schema") == tube_module.SCHEMA:
        return tube_step_module.export(recipe, path)
    return channel_generation_module.rebuild(recipe, path)


def recover(arrays, folder, model=None):
    observations_module.frame(arrays)
    p, n = arrays["points_mm"], arrays["normals"]
    probs = None if model is None else segmentation_module.planar(model, p, n)
    report = dict(candidate=None, action="request_more_observations", attempts={})
    possible_floor = intermediate_plane(p, n)
    reason = "possible pocket or step between opposing faces"
    if probs is not None:
        labels = segmentation_module.regions(p, n, probs)
        report["planar_regions"] = int(labels.max() + 1)
    for name, method, args in (
        ("profile", profile_module.recover, (probs,)),
        ("ribbon", ribbon_module.recover, ()),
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
                axis = occupancy_generation_module.read(stage / "recipe.json")["axes"][2]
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
            prior = tube_generation_module.generate(arrays, output=stage, **upstream)
        if prior and prior["candidate"]:
            report = dict(prior, projection_review=review(arrays, stage / "part.step"))
        else:
            report, _ = recover(arrays, stage, model)
            if prior:
                report["gen30"] = prior
        sources_module.write(stage / "decision.json", report)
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
            occupancy_generation_module.arguments(cmd)
            cmd.add_argument("--tube", type=Path, required=True)
            cmd.add_argument("--ranker", type=Path)
            cmd.add_argument("--no-preview", action="store_true")
        else:
            cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "rebuild":
        rebuild(occupancy_generation_module.read(args.recipe), args.output)
        return
    upstream = None
    if args.command == "generate":
        upstream = dict(
            net=tube_module.load(args.tube),
            weights=occupancy_generation_module.weights(args),
            timeout=args.loft_timeout,
            curve_timeout=args.curve_timeout,
            preview=not args.no_preview,
            ranker=args.ranker,
        )
    model = segmentation_module.load(args.segment) if args.segment else None
    print(
        json.dumps(
            generate(
                tube_generation_module.observations(args.input),
                args.output,
                model,
                upstream=upstream,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "generate28": "occupancy_generation_module",
        "generate29": "channel_generation_module",
        "generate30": "tube_generation_module",
        "observations23": "observations_module",
        "loft19_eval": "loft_scores_module",
        "repair29": "channel_repair_module",
        "o": "sources_module",
        "profile31": "profile_module",
        "ribbon31": "ribbon_module",
        "segment31": "segmentation_module",
        "tube30": "tube_module",
        "tube30_step": "tube_step_module",
    },
)
