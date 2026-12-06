"""Generate topology-ranked CAD from registered observations."""

import argparse
import json
import os
from pathlib import Path
import shutil

import cadquery as cq
import numpy as np
import formacad.models.adaptive as adaptive_module
import formacad.models.section_field as section_field_module
import formacad.models.spatial_field as spatial_field_module
import formacad.cli.field_generation as field_generation_module
import formacad.solvers.spatial_decode as spatial_decode_module
import formacad.kernel.section_loft as section_loft_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import formacad.kernel.sections as sections_module
import formacad.kernel.spline as spline_module
from formacad.data.mesh_io import check


def replay(source, dest):
    """Reopen frozen Gen-26 candidates. No reference scores are copied."""
    report = json.loads((source / "decision.json").read_text())
    meshes = {}
    hashes = {}
    dest.mkdir()
    for key, g in report["genus"].items():
        check(key in ("polygon", "spline", "adaptive", "loft"), "unknown candidate")
        rel = Path("previous") / key if key in ("polygon", "spline") else Path(key)
        folder = dest / rel
        folder.mkdir(parents=True)
        for name in ("recipe.json", "part.step", "checks.json"):
            src = source / rel / name
            if name == "checks.json" and not src.exists():
                continue
            shutil.copyfile(src, folder / name)
            hashes[str(rel / name)] = sources_module.digest((folder / name).read_bytes())
        imported = cq.importers.importStep(str(folder / "part.step"))
        check(len(imported.vals()) == 1, "multiple STEP roots")
        shape = imported.val()
        check(shape.isValid() and sections_module.genus(shape) == g, "invalid replay")
        meshes[key] = (
            section_loft_module.tessellate(shape)
            if key == "loft"
            else loft_scores_module.triangles(shape)
        )
    check(
        report["candidate"] is None or report["candidate"] in meshes, "missing previous selection"
    )
    sources_module.write(dest / "decision.json", report)
    sources_module.write(dest / "replay.json", hashes)
    return report, meshes


def generate(arrays, weights, output, *, baseline=None, timeout=None):
    a, s, f, h = weights
    *_, center, span = observations_module.frame(arrays)
    prob = spatial_field_module.predict(spatial_field_module.load(h), arrays)
    output.mkdir(parents=True)
    if baseline is None:
        old, meshes = field_generation_module.generate(
            arrays,
            adaptive_module.load(a),
            spline_module.load(s),
            section_field_module.load(f),
            output / "base",
            loft_timeout=timeout,
        )
    else:
        old, meshes = replay(baseline, output / "base")
    report, new = spatial_decode_module.generate(prob, center, span, meshes, old["genus"], output)
    report.update(previous=old["candidate"], replayed=baseline is not None)
    # Independent overlap-only ablation on the very same set of checked candidates.
    metrics = report["diagnostics"]
    report["overlap_only"] = max(metrics, key=lambda k: metrics[k]["overlap"], default=None)
    sources_module.write(output / "decision.json", report)
    return report, {**meshes, **new}


def arguments(parser):
    for key in ("attention", "spline", "field26", "field27", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--loft-timeout", type=int, default=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with np.load(args.input, allow_pickle=False) as src:
        arrays = dict(src)
    weights = (args.attention, args.spline, args.field26, args.field27)
    print(
        json.dumps(generate(arrays, weights, args.output, timeout=args.loft_timeout)[0], indent=2)
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "adaptive25": "adaptive_module",
        "field26": "section_field_module",
        "field27": "spatial_field_module",
        "generate26": "field_generation_module",
        "geometry27": "spatial_decode_module",
        "loft26": "section_loft_module",
        "scan": "loft_scores_module",
        "observations23": "observations_module",
        "o": "sources_module",
        "sections23": "sections_module",
        "spline25": "spline_module",
    },
)
