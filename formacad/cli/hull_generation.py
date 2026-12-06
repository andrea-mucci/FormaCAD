"""Compare editable reconstructions using only registered observations."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import shutil

import numpy as np

import formacad.cli.occupancy_generation as occupancy_generation_module
import formacad.cli.tube_generation as tube_generation_module
import formacad.cli.profile_generation as profile_generation_module
import formacad.solvers.hull as hull_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import formacad.solvers.region as region_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.sections as sections_module
import formacad.models.segmentation as segmentation_module
import formacad.kernel.tube as tube_module
from formacad.data.mesh_io import check, depth_views


def rebuild(recipe, path):
    for module in (region_module, hull_module):
        if recipe.get("schema") == module.SCHEMA:
            return module.export(recipe, path)
    profile_generation_module.rebuild(recipe, path)
    return channel_repair_module.reopen(path)


def evidence(arrays, tri):
    *_, center, span = observations_module.frame(arrays)
    support = channel_repair_module.support(arrays["points_mm"], arrays["normals"], span, tri)
    projection = profile_generation_module.views(arrays, tri)
    depth, mask, _ = depth_views(
        tri, dict(center_mm=center, extent_mm=[62 * float(arrays["pitch_mm"])] * 3)
    )
    tail = []
    loss = support["error"]
    for i, v in enumerate(projection["views"]):
        common = mask[i] & arrays["mask"][i]
        residual = abs(depth[i][common] - arrays["depth_mm"][i][common]) / span[i]
        tail.append(float((residual > 0.15).mean()))
        loss += (1 - v["iou"] + v["mean_depth_error"] + 0.05 * min(3, v["changed_openings"])) / 3
    eligible = (
        projection["accepted"]
        and support["accepted"]
        and min(support["observed"], support["supported"]) >= 0.94
        and support["aligned"] >= 0.80
        and all(v["iou"] >= 0.92 and v["mean_depth_error"] <= 0.045 for v in projection["views"])
        and max(tail) <= 0.04
    )
    return dict(
        loss=float(loss),
        eligible=bool(eligible),
        surface=support,
        projection=projection,
        depth_tail=tail,
    )


def choose(scores):
    options = [k for k, v in scores.items() if k != "prior" and v.get("eligible")]
    best = min(options, key=lambda k: scores[k]["loss"], default=None)
    if "prior" in scores:
        if best is None:
            return "prior"
        # Preserve unflagged returns. Silhouettes can erase recesses even at low loss.
        if not scores["prior"].get("flagged"):
            return "prior"
        repair = not scores[best].get("flagged")
        margin = 1.0 if repair else 0.75
        if scores[best]["loss"] >= margin * scores["prior"]["loss"]:
            return "prior"
    return best


def select(arrays, prior, output, model=None):
    """Prior is a Gen-31 result directory or None. Preserve it for comparison."""
    import formacad.inspect.hull_audit as hull_audit_module

    observations_module.frame(arrays)
    check(not output.exists(), "choose fresh output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        stage = work / "selected"
        stage.mkdir()
        scores = {}
        paths = {}
        audits = {}
        tunnels = {}
        if (
            prior is not None
            and occupancy_generation_module.read(prior / "decision.json")["candidate"]
        ):
            paths["prior"] = prior
            shape = channel_repair_module.reopen(prior / "part.step")
            tri = loft_scores_module.triangles(shape)
            tunnels["prior"] = sections_module.genus(shape)
            try:
                scores["prior"] = evidence(arrays, tri)
            except ValueError as exc:
                scores["prior"] = dict(reason=str(exc), loss=100.0)
            audits["prior"] = hull_audit_module.inspect(arrays, tri, tunnels["prior"])
            scores["prior"]["flagged"] = not audits["prior"]["accepted"]
        for name in ("specialist", "region", "hull"):
            if "prior" in scores and not scores["prior"]["flagged"]:
                break
            folder = work / name
            folder.mkdir()
            try:
                if name == "specialist":
                    detail, tri = profile_generation_module.recover(arrays, folder, model)
                elif name == "region":
                    probs = (
                        None
                        if model is None
                        else segmentation_module.planar(
                            model, arrays["points_mm"], arrays["normals"]
                        )
                    )
                    detail, tri = region_module.recover(arrays, folder, probs)
                else:
                    recipe = hull_module.infer(
                        arrays, margin=4 if scores.get("prior", {}).get("flagged") else 2
                    )
                    shape = hull_module.export(recipe, folder / "part.step")
                    tri = loft_scores_module.triangles(shape)
                    sources_module.write(folder / "recipe.json", recipe)
                if tri is None:
                    scores[name] = dict(eligible=False, detail=detail)
                    continue
                scores[name] = evidence(arrays, tri)
                tunnels[name] = (
                    sections_module.genus(shape) if name == "hull" else detail["tunnels"]
                )
                audits[name] = hull_audit_module.inspect(arrays, tri, tunnels[name])
                scores[name]["flagged"] = not audits[name]["accepted"]
                if name == "hull":
                    scores[name]["possible_hidden_detail"] = hull_module.hidden_plane(arrays)
                paths[name] = folder
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                scores[name] = dict(eligible=False, reason=str(exc))
        winner = choose(scores)
        report = dict(
            candidate=winner,
            comparisons=scores,
            action="request_more_observations",
            learned_planes=model is not None,
        )
        if winner:
            # A lower observation loss can still erase real geometry. Keep the
            # incumbent available for side-by-side inspection after staging ends.
            report["review_required"] = True
            if winner != "prior" and "prior" in paths:
                previous = stage / "previous"
                previous.mkdir()
                for file in ("recipe.json", "part.step", "decision.json"):
                    shutil.copyfile(paths["prior"] / file, previous / file)
                report["previous"] = "previous"
            for file in ("recipe.json", "part.step"):
                shutil.copyfile(paths[winner] / file, stage / file)
            audit = audits[winner]
            if scores[winner].get("possible_hidden_detail"):
                audit["accepted"] = False
                audit["reasons"].append("possible_hidden_detail")
            report.update(
                tunnels=tunnels[winner],
                audit=audit,
                action="review" if audit["accepted"] else "inspect_topology",
                schema=occupancy_generation_module.read(stage / "recipe.json").get(
                    "schema", "analytic"
                ),
            )
        sources_module.write(stage / "decision.json", report)
        stage.rename(output)
    return report


def generate(arrays, output, model=None, upstream=None):
    check(not output.exists(), "choose fresh output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        prior = Path(tmp) / "prior"
        if upstream is not None:
            profile_generation_module.generate(arrays, prior, model, upstream=upstream)
        return select(arrays, prior if upstream is not None else None, output, model)


def options(cmd):
    occupancy_generation_module.arguments(cmd)
    cmd.add_argument("--tube", type=Path, required=True)


def upstream(args):
    return dict(
        net=tube_module.load(args.tube),
        weights=occupancy_generation_module.weights(args),
        timeout=args.loft_timeout,
        curve_timeout=args.curve_timeout,
        preview=False,
    )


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
            options(cmd)
        else:
            cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "rebuild":
        rebuild(occupancy_generation_module.read(args.recipe), args.output)
        return
    model = segmentation_module.load(args.segment) if args.segment else None
    print(
        json.dumps(
            generate(
                tube_generation_module.observations(args.input),
                args.output,
                model,
                upstream(args) if args.command == "generate" else None,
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
        "generate30": "tube_generation_module",
        "generate31": "profile_generation_module",
        "hull32": "hull_module",
        "loft19_eval": "loft_scores_module",
        "observations23": "observations_module",
        "o": "sources_module",
        "region32": "region_module",
        "repair29": "channel_repair_module",
        "sections23": "sections_module",
        "segment31": "segmentation_module",
        "tube30": "tube_module",
    },
)
