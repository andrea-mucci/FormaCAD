"""Experimental learned reconstruction for inspection only. Hidden features can be missed."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from formacad.data import camera
from formacad.data.private_io import disable_crash_dumps, private_output
from formacad.kernel import program
from formacad.kernel.deadline import bounded
from formacad.models import program as network
from formacad.solvers.program_fit import refine


def _export(code, path):
    program.roundtrip(code, path)


def run(observation, weights, output, request="", measurements=(), step_for_review=False):
    torch.set_num_threads(1)
    obs = camera.read_observation(observation, allow_high_resolution=True)
    model = network.load(weights)
    raw = bounded(120, network.predict, model, obs, request=request, measurements=measurements)
    fitted, objective = refine(raw, obs)
    record = dict(
        camera_sha256=camera.camera_digest(obs),
        weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        raw_network=raw,
        after_solver=fitted if objective["accepted"] else None,
        accepted=objective["accepted"],
        status="review" if objective["accepted"] else "refused",
        raw_is_diagnostic_only=True,
        objective=objective,
        request=request,
        supplied_mm=list(measurements),
        approved=False,
        review_required=True,
        warning="Experimental. Verify every feature, scale and interior independently.",
    )
    private_output(output)
    with TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp) / "draft"
        folder.mkdir()
        if step_for_review and objective["accepted"]:
            bounded(60, _export, fitted, folder / "review.step")
        (folder / "proposal.json").write_text(json.dumps(record, allow_nan=False, indent=2))
        folder.rename(output / "draft")
    return dict(
        approved=False,
        review_required=True,
        accepted=objective["accepted"],
        step_reopened=step_for_review and objective["accepted"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("weights", type=Path, help="trusted local program checkpoint")
    parser.add_argument("output", type=Path, help="fresh directory outside version control")
    parser.add_argument("--request", default="")
    parser.add_argument("--measurements", nargs="+", type=float, default=())
    parser.add_argument("--step-for-review", action="store_true")
    os.umask(0o077)
    disable_crash_dumps()
    try:
        print(json.dumps(run(**vars(parser.parse_args(argv)))))
    except Exception:
        raise SystemExit(
            "No draft. Check the six views, trusted weights, decoded geometry and output."
        ) from None
