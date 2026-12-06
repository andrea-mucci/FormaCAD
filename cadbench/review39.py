"""Cross-check a fluted draft against the original views and a separate adaptive field."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import aperture39, generate26, intake38, observations23, organic16, refine39, shared39
from .benchmark28 import digest
from .organic16_mesh import check


def compare(mask, draft, through):
    check(
        mask.dtype == draft.dtype == bool and mask.shape == draft.shape == (64,) * 3,
        "expected registered 64 cubed Boolean volumes",
    )
    union = (mask | draft).sum()
    check(union, "empty comparison")
    expected = [1, through, 0]
    field, solid = intake38.betti(mask), intake38.betti(draft)
    return dict(
        iou=float((mask & draft).sum() / union),
        expected=expected,
        adaptive_grid=field,
        draft_grid=solid,
        count_conflict=field != expected or solid != expected,
    )


def run(editor, refiner, observations, instruction, output):
    check(not output.exists(), "choose a fresh destination")
    paths = dict(editor=editor, refiner=refiner, capture=observations)
    hashes = {k: digest(p) for k, p in paths.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "review"
        stage.mkdir(mode=0o700)
        draft = stage / "draft"
        proposal = shared39.generate(editor, observations, instruction, draft, step=True)
        tri = aperture39.loft19_eval.triangles(aperture39.repair29.reopen(draft / "part.step"))
        with np.load(observations, allow_pickle=False) as arrays:
            points, normals, cameras, center, span = observations23.frame(arrays)
            views = aperture39.compare(arrays, tri)
        p = refine39.predict(*refine39.load(refiner), (points, normals, cameras))
        refine39.archive(stage / "adaptive.npz", p, center, span, [True] * 3, hashes["refiner"])
        grid = compare(
            p >= 0.5, generate26.raster(tri, center, span, 64), proposal["recipe"]["through"]
        )
        conflict = bool(
            proposal["section_conflict"] or views["conflicting_views"] or grid["count_conflict"]
        )
        result = dict(
            review_required=True,
            inputs=hashes,
            draft_review=digest(draft / "review.json"),
            views=views,
            grid=grid,
            edit_status=proposal["status"],
            next_action="inspect_sections"
            if conflict
            else ("clarify_edit" if proposal["status"] == "ask" else "review_draft"),
        )
        check(all(digest(p) == hashes[k] for k, p in paths.items()), "changed input")
        organic16.write(stage / "comparison.json", result)
        stage.rename(output)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("editor", "refiner", "observations", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--instruction", required=True)
    print(run(**vars(parser.parse_args()))["next_action"])
