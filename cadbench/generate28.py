"""Generate editable alternatives from registered observations and sparse subcell predictions."""

import argparse
import json
import os
from pathlib import Path
import shutil

import cadquery as cq
import numpy as np

from . import field28, generate27, geometry28, loft19_eval, observations23, sections23
from . import organic16 as o
from .organic16_mesh import check


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=o.unique)


def replay(source, dest):
    """Reopen a trusted Gen-27 case without passing reference scores to inference."""
    old = read(source / "decision.json")
    dest.mkdir()
    prior, meshes = generate27.replay(source / "base", dest / "base")
    check(prior["candidate"] == old["previous"], "inconsistent earlier choice")
    genus = dict(prior["genus"])
    hashes = {"base/" + k: v for k, v in read(dest / "base/replay.json").items()}
    if "fine" in old["genus"]:
        folder = dest / "fine"
        folder.mkdir()
        for name in ("part.step", "recipe.json"):
            path = folder / name
            shutil.copyfile(source / "fine" / name, path)
            hashes["fine/" + name] = o.digest(path.read_bytes())
        imported = cq.importers.importStep(str(folder / "part.step"))
        check(len(imported.vals()) == 1 and imported.val().isValid(), "invalid fine STEP")
        genus["fine"] = sections23.genus(imported.val())
        meshes["fine"] = loft19_eval.triangles(imported.val())
    check(genus == old["genus"], "changed replay topology")
    check(old["candidate"] is None or old["candidate"] in meshes, "missing selection")
    o.write(dest / "decision.json", old)
    o.write(dest / "replay.json", hashes)
    return old, meshes


def generate(arrays, weights, output, *, baseline=None, timeout=180, curve_timeout=75):
    *_, center, span = observations23.frame(arrays)
    prob, info, ids, children = field28.detail(field28.load(weights[-1]), arrays)
    output.mkdir(parents=True)
    if baseline is None:
        old, meshes = generate27.generate(arrays, weights[:-1], output / "base", timeout=timeout)
    else:
        old, meshes = replay(baseline, output / "base")
    report, new = geometry28.generate(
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
    o.write(output / "decision.json", report)
    return report, {**meshes, **new}, (prob, ids, children)


def arguments(parser):
    generate27.arguments(parser)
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
