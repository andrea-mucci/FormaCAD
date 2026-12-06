"""Generate editable alternatives from registered observations and sparse subcell predictions."""

import argparse
import json
import os
from pathlib import Path
import shutil

import cadquery as cq
import numpy as np

import formacad.models.occupancy as occupancy_module
import formacad.cli.spatial_generation as spatial_generation_module
import formacad.solvers.occupancy_decode as occupancy_decode_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.observations as observations_module
import formacad.kernel.sections as sections_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=sources_module.unique)


def replay(source, dest):
    """Reopen a trusted Gen-27 case without passing reference scores to inference."""
    old = read(source / "decision.json")
    dest.mkdir()
    prior, meshes = spatial_generation_module.replay(source / "base", dest / "base")
    check(prior["candidate"] == old["previous"], "inconsistent earlier choice")
    genus = dict(prior["genus"])
    hashes = {"base/" + k: v for k, v in read(dest / "base/replay.json").items()}
    if "fine" in old["genus"]:
        folder = dest / "fine"
        folder.mkdir()
        for name in ("part.step", "recipe.json"):
            path = folder / name
            shutil.copyfile(source / "fine" / name, path)
            hashes["fine/" + name] = sources_module.digest(path.read_bytes())
        imported = cq.importers.importStep(str(folder / "part.step"))
        check(len(imported.vals()) == 1 and imported.val().isValid(), "invalid fine STEP")
        genus["fine"] = sections_module.genus(imported.val())
        meshes["fine"] = loft_scores_module.triangles(imported.val())
    check(genus == old["genus"], "changed replay topology")
    check(old["candidate"] is None or old["candidate"] in meshes, "missing selection")
    sources_module.write(dest / "decision.json", old)
    sources_module.write(dest / "replay.json", hashes)
    return old, meshes


def generate(arrays, weights, output, *, baseline=None, timeout=180, curve_timeout=75):
    *_, center, span = observations_module.frame(arrays)
    prob, info, ids, children = occupancy_module.detail(occupancy_module.load(weights[-1]), arrays)
    output.mkdir(parents=True)
    if baseline is None:
        old, meshes = spatial_generation_module.generate(
            arrays, weights[:-1], output / "base", timeout=timeout
        )
    else:
        old, meshes = replay(baseline, output / "base")
    report, new = occupancy_decode_module.generate(
        prob,
        center,
        span,
        meshes,
        old["genus"],
        old["candidate"],
        output,
        detail=(ids, children),
        timeout=curve_timeout,
    )
    report.update(previous=old["candidate"], refinement=info, replayed=baseline is not None)
    sources_module.write(output / "decision.json", report)
    return report, {**meshes, **new}, (prob, ids, children)


def arguments(parser):
    spatial_generation_module.arguments(parser)
    parser.add_argument("--field28", required=True, type=Path)
    parser.add_argument("--curve-timeout", type=int, default=75)


def weights(args):
    check(min(args.loft_timeout, args.curve_timeout) > 0, "timeouts must be positive")
    return args.attention, args.spline, args.field26, args.field27, args.field28


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with np.load(args.input, allow_pickle=False) as src:
        arrays = dict(src)
    result, _, _ = generate(
        arrays,
        weights(args),
        args.output,
        timeout=args.loft_timeout,
        curve_timeout=args.curve_timeout,
    )
    print(json.dumps(result, indent=2))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "field28": "occupancy_module",
        "generate27": "spatial_generation_module",
        "geometry28": "occupancy_decode_module",
        "loft19_eval": "loft_scores_module",
        "observations23": "observations_module",
        "sections23": "sections_module",
        "o": "sources_module",
    },
)
