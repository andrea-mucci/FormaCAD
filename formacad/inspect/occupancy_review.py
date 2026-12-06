"""Independent observation coverage check for a selected STEP file."""

import argparse
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np

import formacad.data.observations as observations_module
from formacad.data.mesh_io import check


def selected(folder, name):
    paths = {
        "curved": "curved",
        "fine": "base/fine",
        "adaptive": "base/base/adaptive",
        "loft": "base/base/loft",
        "polygon": "base/base/previous/polygon",
        "spline": "base/base/previous/spline",
    }
    check(name in paths, "unknown candidate")
    return folder / paths[name] / "part.step"


def audit(arrays, folder, name):
    if name is None:
        return dict(action="request_more_observations", reason="no selected solid")
    _, _, _, _, span = observations_module.frame(arrays)
    points = np.asarray(arrays["points_mm"], float)
    result = cq.importers.importStep(str(selected(folder, name)))
    check(len(result.vals()) == 1 and result.val().isValid(), "invalid selected STEP")
    box = result.val().BoundingBox()
    low = np.array([box.xmin, box.ymin, box.zmin])
    high = np.array([box.xmax, box.ymax, box.zmax])
    # Allow one parent cell of sampling error on each axis. Even a perfect
    # bounding box says nothing about interior openings or surface fidelity.
    outside = ((points < low - span / 64) | (points > high + span / 64)).any(axis=1)
    return dict(
        action="request_more_observations" if outside.mean() > 0.5 else "review",
        candidate=name,
        points=len(points),
        outside=int(outside.sum()),
        outside_fraction=float(outside.mean()),
        extent_ratio=((high - low) / span).tolist(),
        margin_mm=(span / 64).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    decision = json.loads((args.folder / "decision.json").read_text())
    with np.load(args.input, allow_pickle=False) as src:
        print(json.dumps(audit(src, args.folder, decision["candidate"]), indent=2))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"observations23": "observations_module"})
