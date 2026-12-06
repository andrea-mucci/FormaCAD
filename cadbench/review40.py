"""Compare an editable fluted draft, registered cameras and the raw and projected fields."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import aperture39, generate26, observations23, organic16, refine39, review39
from . import shared40, topology40
from .benchmark28 import digest
from .organic16_mesh import check


def inspect_field(prob, draft, through):
    mask = prob >= 0.5
    counts = review39.compare(mask, draft, through)
    openings = {axis: aperture39.match(draft.any(i), mask.any(i)) for i, axis in enumerate("zxy")}
    return dict(
        iou=counts["iou"],
        expected=counts["expected"],
        field=counts["adaptive_grid"],
        draft=counts["draft_grid"],
        openings=openings,
        conflict=counts["count_conflict"]
        or any(v["missed"] or v["extra"] for v in openings.values()),
    )


def decision(proposal, views, raw, projected, audit):
    # Even an apparent repair needs inspection when the original evidence disagrees.
    if (
        proposal["section_conflict"]
        or views["conflicting_views"]
        or raw["conflict"]
        or projected["conflict"]
        or audit["conflicting_views"]
    ):
        return "inspect_sections"
    return "clarify_edit" if proposal["status"] == "ask" else "review_draft"


def run(editor, refiner, observations, instruction, output, single_shell):
    check(single_shell is True, "confirm one material component with no enclosed cavities")
    check(not output.exists(), "choose a fresh destination")
    paths = dict(editor=editor, refiner=refiner, capture=observations)
    hashes = {k: digest(p) for k, p in paths.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "review"
        stage.mkdir(mode=0o700)
        draft = stage / "draft"
        proposal = shared40.generate(editor, observations, instruction, draft, step=True)
        tri = aperture39.loft19_eval.triangles(aperture39.repair29.reopen(draft / "part.step"))
        with np.load(observations, allow_pickle=False) as arrays:
            points, normals, cameras, center, span = observations23.frame(arrays)
            views = aperture39.compare(arrays, tri)
        mask = generate26.raster(tri, center, span, 64)
        adaptive = refine39.predict(*refine39.load(refiner), (points, normals, cameras))
        projected, audit = topology40.project(adaptive, cameras)
        grids = {}
        for key, prob in (("adaptive", adaptive), ("projected", projected)):
            refine39.archive(
                stage / (key + ".npz"), prob, center, span, [True] * 3, hashes["refiner"]
            )
            grids[key] = inspect_field(prob, mask, proposal["recipe"]["through"])
        result = dict(
            private=True,
            review_required=True,
            inputs=hashes,
            instruction_sha256=organic16.digest(instruction.encode()),
            draft_review=digest(draft / "review.json"),
            views=views,
            grids=grids,
            projection=audit,
            edit_status=proposal["status"],
            next_action=decision(proposal, views, grids["adaptive"], grids["projected"], audit),
        )
        check(all(digest(p) == hashes[k] for k, p in paths.items()), "changed input")
        organic16.write(stage / "comparison.json", result)
        stage.rename(output)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("editor", "refiner", "observations", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument(
        "--single-shell",
        action="store_true",
        required=True,
        help="Confirm one material component and no enclosed cavities",
    )
    print(run(**vars(p.parse_args()))["next_action"])
