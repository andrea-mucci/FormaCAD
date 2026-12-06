"""Try editable tube recovery after a Gen-29 abstention, or run the specialist alone."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from . import generate28, generate29, loft19_eval, organic16 as o, repair29, tube30, tube30_step
from .organic16_mesh import check, read_mesh, targets


def recover(arrays, net, folder):
    p, n = (np.asarray(arrays[k], float) for k in ("points_mm", "normals"))
    report = dict(candidate=None, action="request_more_observations")
    try:
        error, r = tube30.infer(p, n, net)
        report["relative_residual"] = error
        check(error < 0.09, "poor tube residual")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            solid = tube30_step.export(r, stage / "part.step")
            tri = loft19_eval.triangles(solid)
            audit = repair29.support(p, n, np.ptp(p, axis=0), tri)
            report["support"] = audit
            check(
                audit["accepted"]
                and min(audit[k] for k in ("aligned", "observed", "supported")) >= 0.90,
                "insufficient surface support",
            )
            o.write(stage / "recipe.json", r)
            for name in ("part.step", "recipe.json"):
                os.link(stage / name, folder / name)
            report.update(candidate="tube", action="review", tunnels=int(r["angle_deg"] == 360))
            return report, tri
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        report["reason"] = str(exc)
        return report, None


def ranked_preview(arrays, field_path, ranker_path, stage):
    from . import field28, field29, observations23, topo30

    ranker = topo30.load(ranker_path, field_path)
    *_, center, span = observations23.frame(arrays)
    try:
        scores, info = topo30.predict(field28.load(field_path), ranker, arrays)
        tri = field29.surface(scores, center, span)
        audit = repair29.support(arrays["points_mm"], arrays["normals"], span, tri)
        if audit["accepted"]:
            field29.write_stl(stage / "ranked-preview.stl", tri)
        return dict(exported=audit["accepted"], audit=audit, refinement=info)
    except ValueError as exc:
        return dict(exported=False, reason=str(exc))


def generate(
    arrays, net, output, weights=None, timeout=180, curve_timeout=75, preview=True, ranker=None
):
    check(
        ranker is None or (weights is not None and preview),
        "ranked preview requires full generation and previews",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), "choose a fresh output")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        if weights is None:
            stage.mkdir()
            report = None
        else:
            report = generate29.generate(
                arrays,
                weights,
                stage,
                timeout=timeout,
                curve_timeout=curve_timeout,
                preview=preview,
            )
        if not report or not report["candidate"]:
            result, _ = recover(arrays, net, stage)
            if report:
                result["gen29"] = report
            report = result
        if ranker is not None:
            report["ranked_preview"] = ranked_preview(arrays, weights[-1], ranker, stage)
        o.write(stage / "decision.json", report)
        stage.rename(output)
    return report


def observations(path):
    suffix = path.suffix.lower()
    if suffix in (".stl", ".obj"):
        check(path.stat().st_size <= 32 * 1024**2, "mesh exceeds input bound")
        return targets(read_mesh(path.read_bytes(), suffix))[1]
    check(suffix == ".npz", "expected millimetre STL, OBJ or NPZ")
    with np.load(path, allow_pickle=False) as src:
        return {
            k: src[k]
            for k in ("points_mm", "normals", "center_mm", "depth_mm", "mask", "pitch_mm")
            if k in src
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("output", type=Path)
    train.add_argument("--count", type=int, default=768)
    edit = sub.add_parser("rebuild")
    edit.add_argument("recipe", type=Path)
    edit.add_argument("output", type=Path)
    for name in ("generate", "tube"):
        cmd = sub.add_parser(name)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("--tube", required=True, type=Path)
        if name == "generate":
            generate28.arguments(cmd)
            cmd.add_argument("--no-preview", action="store_true")
            cmd.add_argument(
                "--ranker", type=Path, help="also screen a separate learned topology preview"
            )
        else:
            cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "train":
        print(tube30.train(args.output, args.count))
    elif args.command == "rebuild":
        recipe = generate28.read(args.recipe)
        if recipe.get("schema") == tube30.SCHEMA:
            tube30_step.export(recipe, args.output)
        else:
            generate29.rebuild(recipe, args.output)
    else:
        options = {}
        if args.command == "generate":
            options = dict(
                weights=generate28.weights(args),
                timeout=args.loft_timeout,
                curve_timeout=args.curve_timeout,
                preview=not args.no_preview,
                ranker=args.ranker,
            )
        arrays = observations(args.input)
        print(
            json.dumps(generate(arrays, tube30.load(args.tube), args.output, **options), indent=2)
        )


if __name__ == "__main__":
    main()
