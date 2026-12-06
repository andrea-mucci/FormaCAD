"""Compare editable reconstructions using only registered observations."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import shutil

import numpy as np

from . import (
    generate28,
    generate30,
    generate31,
    hull32,
    loft19_eval,
    observations23,
    organic16 as o,
    region32,
    repair29,
    sections23,
    segment31,
    tube30,
)
from .organic16_mesh import check, depth_views


def rebuild(recipe, path):
    for module in (region32, hull32):
        if recipe.get("schema") == module.SCHEMA:
            return module.export(recipe, path)
    generate31.rebuild(recipe, path)
    return repair29.reopen(path)


def evidence(arrays, tri):
    *_, center, span = observations23.frame(arrays)
    support = repair29.support(arrays["points_mm"], arrays["normals"], span, tri)
    projection = generate31.views(arrays, tri)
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
    from . import audit32

    observations23.frame(arrays)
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
        if prior is not None and generate28.read(prior / "decision.json")["candidate"]:
            paths["prior"] = prior
            shape = repair29.reopen(prior / "part.step")
            tri = loft19_eval.triangles(shape)
            tunnels["prior"] = sections23.genus(shape)
            try:
                scores["prior"] = evidence(arrays, tri)
            except ValueError as exc:
                scores["prior"] = dict(reason=str(exc), loss=100.0)
            audits["prior"] = audit32.inspect(arrays, tri, tunnels["prior"])
            scores["prior"]["flagged"] = not audits["prior"]["accepted"]
        for name in ("specialist", "region", "hull"):
            if "prior" in scores and not scores["prior"]["flagged"]:
                break
            folder = work / name
            folder.mkdir()
            try:
                if name == "specialist":
                    detail, tri = generate31.recover(arrays, folder, model)
                elif name == "region":
                    probs = (
                        None
                        if model is None
                        else segment31.planar(model, arrays["points_mm"], arrays["normals"])
                    )
                    detail, tri = region32.recover(arrays, folder, probs)
                else:
                    recipe = hull32.infer(
                        arrays, margin=4 if scores.get("prior", {}).get("flagged") else 2
                    )
                    shape = hull32.export(recipe, folder / "part.step")
                    tri = loft19_eval.triangles(shape)
                    o.write(folder / "recipe.json", recipe)
                if tri is None:
                    scores[name] = dict(eligible=False, detail=detail)
                    continue
                scores[name] = evidence(arrays, tri)
                tunnels[name] = sections23.genus(shape) if name == "hull" else detail["tunnels"]
                audits[name] = audit32.inspect(arrays, tri, tunnels[name])
                scores[name]["flagged"] = not audits[name]["accepted"]
                if name == "hull":
                    scores[name]["possible_hidden_detail"] = hull32.hidden_plane(arrays)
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
                schema=generate28.read(stage / "recipe.json").get("schema", "analytic"),
            )
        o.write(stage / "decision.json", report)
        stage.rename(output)
    return report


def generate(arrays, output, model=None, upstream=None):
    check(not output.exists(), "choose fresh output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        prior = Path(tmp) / "prior"
        if upstream is not None:
            generate31.generate(arrays, prior, model, upstream=upstream)
        return select(arrays, prior if upstream is not None else None, output, model)


def options(cmd):
    generate28.arguments(cmd)
    cmd.add_argument("--tube", type=Path, required=True)


def upstream(args):
    return dict(
        net=tube30.load(args.tube),
        weights=generate28.weights(args),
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
        rebuild(generate28.read(args.recipe), args.output)
        return
    model = segment31.load(args.segment) if args.segment else None
    print(
        json.dumps(
            generate(
                generate30.observations(args.input),
                args.output,
                model,
                upstream(args) if args.command == "generate" else None,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
