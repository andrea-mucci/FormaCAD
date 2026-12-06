"""Audit topology supervision at multiple resolutions in a reviewed training release."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

import formacad.cli.field_generation as field_generation_module
import formacad.data.hull_intake as hull_intake_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import formacad.models.tool_segmentation as tool_segmentation_module
from formacad.eval.occupancy_benchmark import digest
from formacad.data.mesh_io import check, read_mesh, targets

SIDES = (32, 64, 128)


def betti(mask):
    """Count components, tunnels and cavities with 6-material / 26-void connectivity."""
    a = np.asarray(mask)
    check(a.ndim == 3 and a.size and a.dtype == bool, "expected a nonempty Boolean volume")
    components = ndimage.label(a)[1]
    void = np.pad(~a, 1, constant_values=True)
    cavities = ndimage.label(void, np.ones((3,) * 3, bool))[1] - 1

    # Cubical complex on occupied sample centers. Each fully occupied pair,
    # square and cube contributes once to the alternating cell count.
    def adjacent(x, axis):
        y = np.moveaxis(x, axis, 0)
        return np.moveaxis(y[:-1] & y[1:], 0, axis)

    edges = [adjacent(a, i) for i in range(3)]
    faces = [adjacent(edges[i], (i + 1) % 3) for i in range(3)]
    cubes = adjacent(faces[0], 2)
    count = np.count_nonzero
    chi = count(a) - sum(map(count, edges)) + sum(map(count, faces)) - count(cubes)
    tunnels = components + cavities - chi
    check(tunnels >= 0, "inconsistent grid Euler characteristic")
    return [int(components), int(tunnels), int(cavities)]


def labels(tri, fingerprint):
    meta, arrays = targets(tri)
    check(meta["normalized_sha256"] == fingerprint, "changed geometry")
    # Admission requires one connected oriented closed triangular manifold.
    source = [1, 1 - (2 * meta["vertices"] - meta["faces"]) // 4, 0]
    center, span = observations_module.frame(arrays)[3:]
    grids = {}
    for side in SIDES:
        mask = field_generation_module.raster(tri, center, span, side)
        b = betti(mask)
        grids[str(side)] = dict(betti=b, counts_match=b == source, occupied=int(mask.sum()))
    return dict(geometry=fingerprint, source=source, grids=grids)


def build(batch, output):
    check(not output.exists(), "choose fresh output")
    root = batch / "training"
    history = [Path(line) for line in (batch / "roots").read_text().splitlines()]
    check(history and len(set(history)) == len(history), "missing or repeated history")
    policy = tool_segmentation_module.read(batch / "policy.json")
    paths = history + [root / "bounded"]
    before = hull_intake_module.indexes(paths)
    n = hull_intake_module.verify(root, "training", history, batch, policy=policy)
    rows = []
    for row, fp in tool_segmentation_module.cohort(root, train=True):
        tri = read_mesh(sources_module.asset(root, row, sources_module.LIMIT), ".stl")
        rows.append(dict(asset=row["asset_id"], **labels(tri, fp)))
    check(len(rows) == n and before == hull_intake_module.indexes(paths), "changed release")
    matches = {str(s): sum(r["grids"][str(s)]["counts_match"] for r in rows) for s in SIDES}
    result = dict(
        schema="formacad.private.topology38.v1",
        split="train",
        supervision_only=True,
        protected=before[:-1],
        index=before[-1],
        credits=digest(root / "CREDITS.txt"),
        matches=matches,
        rows=rows,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "labels.json"
        sources_module.write(path, result)
        path.chmod(0o600)
        os.link(path, output)
    return dict(training=n, matches=matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    print(build(**vars(parser.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "generate26": "field_generation_module",
        "intake32": "hull_intake_module",
        "observations23": "observations_module",
        "o": "sources_module",
        "segment35": "tool_segmentation_module",
    },
)
