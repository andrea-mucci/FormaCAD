"""Generate reviewed STEP candidates and an optional, separately labelled mesh preview."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import formacad.models.channel_field as channel_field_module
import formacad.cli.occupancy_generation as occupancy_generation_module
import formacad.kernel.section_loft as section_loft_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.sections as sections_module
import formacad.kernel.spline as spline_module
from formacad.data.mesh_io import check


def rebuild(recipe, output):
    schema = recipe.get("schema")
    if schema == section_loft_module.SCHEMA:
        shape = section_loft_module.build(recipe)[0]
    elif schema == spline_module.SCHEMA:
        shape = spline_module.build(recipe)[0]
    elif schema == sections_module.SCHEMA:
        shape = sections_module.build(recipe)
    else:
        check(schema is None and "kind" in recipe, "unknown editable recipe")
        shape = channel_repair_module.build(recipe)
    check(shape.isValid() and shape.Volume() > 0, "invalid rebuilt shape")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "part.step"
        shape.exportStep(str(stage))
        result = channel_repair_module.reopen(stage)
        check(np.isclose(shape.Volume(), result.Volume(), rtol=1e-4), "changed STEP volume")
        if recipe.get("kind") != "sphere":
            check(
                sections_module.genus(shape) == sections_module.genus(result),
                "changed STEP topology",
            )
        os.link(stage, output)


def generate(arrays, weights, output, *, timeout=180, curve_timeout=75, preview=True):
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), "choose fresh output")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        base = Path(tmp) / "candidates"
        stage = Path(tmp) / "result"
        _, _, detail = occupancy_generation_module.generate(
            arrays, weights, base, timeout=timeout, curve_timeout=curve_timeout
        )
        report, _ = channel_repair_module.repair(arrays, base, stage)
        if preview:
            *_, center, span = observations_module.frame(arrays)
            try:
                scores, info = channel_field_module.refine(*detail)
                tri = channel_field_module.surface(scores, center, span)
                audit = channel_repair_module.support(
                    arrays["points_mm"], arrays["normals"], span, tri
                )
                report["preview"] = dict(refinement=info, audit=audit, exported=audit["accepted"])
                if audit["accepted"]:
                    channel_field_module.write_stl(stage / "preview.stl", tri)
            except ValueError as exc:
                report["preview"] = dict(exported=False, reason=str(exc))
        sources_module.write(stage / "decision.json", report)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    edit = sub.add_parser("rebuild")
    edit.add_argument("recipe", type=Path)
    edit.add_argument("output", type=Path)
    run = sub.add_parser("generate")
    occupancy_generation_module.arguments(run)
    run.add_argument("input", type=Path)
    run.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "rebuild":
        rebuild(occupancy_generation_module.read(args.recipe), args.output)
        return
    with np.load(args.input, allow_pickle=False) as src:
        arrays = {
            k: src[k] for k in ("points_mm", "normals", "center_mm", "depth_mm", "mask", "pitch_mm")
        }
    print(
        json.dumps(
            generate(
                arrays,
                occupancy_generation_module.weights(args),
                args.output,
                timeout=args.loft_timeout,
                curve_timeout=args.curve_timeout,
                preview=not args.no_preview,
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
        "field29": "channel_field_module",
        "generate28": "occupancy_generation_module",
        "loft26": "section_loft_module",
        "observations23": "observations_module",
        "o": "sources_module",
        "repair29": "channel_repair_module",
        "sections23": "sections_module",
        "spline25": "spline_module",
    },
)
