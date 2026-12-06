"""Generate reviewed STEP candidates and an optional, separately labelled mesh preview."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from . import (
    field29,
    generate28,
    loft26,
    observations23,
    organic16 as o,
    repair29,
    sections23,
    spline25,
)
from .organic16_mesh import check


def rebuild(recipe, output):
    schema = recipe.get("schema")
    if schema == loft26.SCHEMA:
        shape = loft26.build(recipe)[0]
    elif schema == spline25.SCHEMA:
        shape = spline25.build(recipe)[0]
    elif schema == sections23.SCHEMA:
        shape = sections23.build(recipe)
    else:
        check(schema is None and "kind" in recipe, "unknown editable recipe")
        shape = repair29.build(recipe)
    check(shape.isValid() and shape.Volume() > 0, "invalid rebuilt shape")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "part.step"
        shape.exportStep(str(stage))
        result = repair29.reopen(stage)
        check(np.isclose(shape.Volume(), result.Volume(), rtol=1e-4), "changed STEP volume")
        if recipe.get("kind") != "sphere":
            check(sections23.genus(shape) == sections23.genus(result), "changed STEP topology")
        os.link(stage, output)


def generate(arrays, weights, output, *, timeout=180, curve_timeout=75, preview=True):
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), "choose fresh output")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        base = Path(tmp) / "candidates"
        stage = Path(tmp) / "result"
        _, _, detail = generate28.generate(
            arrays, weights, base, timeout=timeout, curve_timeout=curve_timeout
        )
        report, _ = repair29.repair(arrays, base, stage)
        if preview:
            *_, center, span = observations23.frame(arrays)
            try:
                scores, info = field29.refine(*detail)
                tri = field29.surface(scores, center, span)
                audit = repair29.support(arrays["points_mm"], arrays["normals"], span, tri)
                report["preview"] = dict(refinement=info, audit=audit, exported=audit["accepted"])
                if audit["accepted"]:
                    field29.write_stl(stage / "preview.stl", tri)
            except ValueError as exc:
                report["preview"] = dict(exported=False, reason=str(exc))
        o.write(stage / "decision.json", report)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    edit = sub.add_parser("rebuild")
    edit.add_argument("recipe", type=Path)
    edit.add_argument("output", type=Path)
    run = sub.add_parser("generate")
    generate28.arguments(run)
    run.add_argument("input", type=Path)
    run.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "rebuild":
        rebuild(generate28.read(args.recipe), args.output)
        return
    with np.load(args.input, allow_pickle=False) as src:
        arrays = {
            k: src[k] for k in ("points_mm", "normals", "center_mm", "depth_mm", "mask", "pitch_mm")
        }
    print(
        json.dumps(
            generate(
                arrays,
                generate28.weights(args),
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
