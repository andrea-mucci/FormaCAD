"""Generate topology-ranked CAD from registered observations."""

import argparse
import json
import os
from pathlib import Path
import shutil

import cadquery as cq
import numpy as np
from . import adaptive25, field26, field27, generate26, geometry27, loft26, loft19_eval as scan
from . import observations23, organic16 as o, sections23, spline25
from .organic16_mesh import check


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
            hashes[str(rel / name)] = o.digest((folder / name).read_bytes())
        imported = cq.importers.importStep(str(folder / "part.step"))
        check(len(imported.vals()) == 1, "multiple STEP roots")
        shape = imported.val()
        check(shape.isValid() and sections23.genus(shape) == g, "invalid replay")
        meshes[key] = loft26.tessellate(shape) if key == "loft" else scan.triangles(shape)
    check(
        report["candidate"] is None or report["candidate"] in meshes, "missing previous selection"
    )
    o.write(dest / "decision.json", report)
    o.write(dest / "replay.json", hashes)
    return report, meshes


def generate(arrays, weights, output, *, baseline=None, timeout=None):
    a, s, f, h = weights
    *_, center, span = observations23.frame(arrays)
    prob = field27.predict(field27.load(h), arrays)
    output.mkdir(parents=True)
    if baseline is None:
        old, meshes = generate26.generate(
            arrays,
            adaptive25.load(a),
            spline25.load(s),
            field26.load(f),
            output / "base",
            loft_timeout=timeout,
        )
    else:
        old, meshes = replay(baseline, output / "base")
    report, new = geometry27.generate(prob, center, span, meshes, old["genus"], output)
    report.update(previous=old["candidate"], replayed=baseline is not None)
    # Independent overlap-only ablation on the very same set of checked candidates.
    metrics = report["diagnostics"]
    report["overlap_only"] = max(metrics, key=lambda k: metrics[k]["overlap"], default=None)
    o.write(output / "decision.json", report)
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
