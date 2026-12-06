"""Try editable tube recovery after a Gen-29 abstention, or run the specialist alone."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import formacad.cli.occupancy_generation as occupancy_generation_module
import formacad.cli.channel_generation as channel_generation_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.sources as sources_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.tube as tube_module
import formacad.kernel.tube_step as tube_step_module
from formacad.data.mesh_io import check, read_mesh, targets


def recover(arrays, net, folder):
    p, n = (np.asarray(arrays[k], float) for k in ("points_mm", "normals"))
    report = dict(candidate=None, action="request_more_observations")
    try:
        error, r = tube_module.infer(p, n, net)
        report["relative_residual"] = error
        check(error < 0.09, "poor tube residual")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            solid = tube_step_module.export(r, stage / "part.step")
            tri = loft_scores_module.triangles(solid)
            audit = channel_repair_module.support(p, n, np.ptp(p, axis=0), tri)
            report["support"] = audit
            check(
                audit["accepted"]
                and min(audit[k] for k in ("aligned", "observed", "supported")) >= 0.90,
                "insufficient surface support",
            )
            sources_module.write(stage / "recipe.json", r)
            for name in ("part.step", "recipe.json"):
                os.link(stage / name, folder / name)
            report.update(candidate="tube", action="review", tunnels=int(r["angle_deg"] == 360))
            return report, tri
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        report["reason"] = str(exc)
        return report, None


def ranked_preview(arrays, field_path, ranker_path, stage):
    import formacad.models.occupancy as occupancy_module
    import formacad.models.channel_field as channel_field_module
    import formacad.data.observations as observations_module
    import formacad.models.topology_head as topology_head_module

    ranker = topology_head_module.load(ranker_path, field_path)
    *_, center, span = observations_module.frame(arrays)
    try:
        scores, info = topology_head_module.predict(
            occupancy_module.load(field_path), ranker, arrays
        )
        tri = channel_field_module.surface(scores, center, span)
        audit = channel_repair_module.support(arrays["points_mm"], arrays["normals"], span, tri)
        if audit["accepted"]:
            channel_field_module.write_stl(stage / "ranked-preview.stl", tri)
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
            report = channel_generation_module.generate(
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
        sources_module.write(stage / "decision.json", report)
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
            occupancy_generation_module.arguments(cmd)
            cmd.add_argument("--no-preview", action="store_true")
            cmd.add_argument(
                "--ranker", type=Path, help="also screen a separate learned topology preview"
            )
        else:
            cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "train":
        print(tube_module.train(args.output, args.count))
    elif args.command == "rebuild":
        recipe = occupancy_generation_module.read(args.recipe)
        if recipe.get("schema") == tube_module.SCHEMA:
            tube_step_module.export(recipe, args.output)
        else:
            channel_generation_module.rebuild(recipe, args.output)
    else:
        options = {}
        if args.command == "generate":
            options = dict(
                weights=occupancy_generation_module.weights(args),
                timeout=args.loft_timeout,
                curve_timeout=args.curve_timeout,
                preview=not args.no_preview,
                ranker=args.ranker,
            )
        arrays = observations(args.input)
        print(
            json.dumps(
                generate(arrays, tube_module.load(args.tube), args.output, **options), indent=2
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
        "loft19_eval": "loft_scores_module",
        "o": "sources_module",
        "repair29": "channel_repair_module",
        "tube30": "tube_module",
        "tube30_step": "tube_step_module",
    },
)
