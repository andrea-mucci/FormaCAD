"""Export one unapproved axial draft from an observation-only NPZ using measured geometry or a trusted local checkpoint."""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from formacad.data import axial_examples, visible_samples
from formacad.kernel import axial_program
from formacad.models import axial, train_axial
from formacad.solvers import axial_fit


def read_observation(path, *, rays_only=False):
    keys = set(axial_examples.SHAPES)
    if rays_only:
        keys -= {"points_mm", "normals"}
    expected = {key + ".npy" for key in keys}
    with Path(path).open("rb") as stream:
        with ZipFile(stream) as archive:
            entries = archive.infolist()
            if (
                len(entries) != len(expected)
                or {entry.filename for entry in entries} != expected
                or sum(entry.file_size for entry in entries) > 2**20
            ):
                raise ValueError("unexpected observation fields or size")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            obs = {key: arrays[key] for key in keys}
    if rays_only:
        if obs["mask"].dtype.kind != "b" or any(
            v.shape != axial_examples.SHAPES[k] or v.dtype.kind not in "biuf"
            for k, v in obs.items()
        ):
            raise ValueError("invalid depth fields")
        obs = visible_samples.from_rays(obs, 4404)
    axial_examples.validate_observation(obs)
    return obs


def run(checkpoint, observation, output, *, refine=False, rays_only=False, solver_only=False):
    if solver_only and (checkpoint is not None or refine):
        raise ValueError("solver-only takes no checkpoint or neural refinement flag")
    if type(refine) is not bool or type(solver_only) is not bool:
        raise ValueError("refinement must be explicitly enabled")
    obs = read_observation(observation, rays_only=rays_only)
    if solver_only:
        prior = axial_fit.constant(
            [axial_examples.recipe("train", i) for i in range(axial_examples.COUNTS["train"])]
        )
        proposal = axial_fit.refine(obs, prior)
    else:
        raw = axial.predict(axial.load(checkpoint), obs)
        proposal = axial_fit.refine(obs, raw) if refine else raw
    output = Path(output)
    train_axial.private_output(output)
    review = dict(
        private=True,
        review_required=True,
        approved=False,
        rays_only=rays_only,
        stage="after solver" if refine or solver_only else "raw network",
        neural_draft=not solver_only,
        surface_score=axial_fit.confidence(obs, proposal),
        supplied_measurements=False,
        scope="Axis-aligned box or cylinder with one centered vertical bore only. Check stock, bore, placement and all dimensions manually.",
    )
    (output / "review.json").write_text(json.dumps(review, indent=2) + "\n")
    if refine:
        (output / "raw_network.json").write_text(json.dumps(raw, allow_nan=False, indent=2) + "\n")
    axial_program.export(proposal, output / "draft")
    return dict(review_required=True, stage=review["stage"], step_round_trip_checked=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, nargs="?", help="Trusted local weights. Omit for --solver-only."
    )
    parser.add_argument(
        "--solver-only",
        action="store_true",
        help="Use the measured fit with a neutral fallback, without neural weights.",
    )
    parser.add_argument("observation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Run the numerical solver on the network draft before export.",
    )
    parser.add_argument(
        "--rays-only",
        action="store_true",
        help="Read only depth, mask, camera center and pitch. Derive oriented samples from visible rays.",
    )
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        result = run(**vars(args))
    except Exception:
        raise SystemExit(
            "Draft failed. Check local inputs, geometry and the fresh private destination. Discard incomplete exports."
        ) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
