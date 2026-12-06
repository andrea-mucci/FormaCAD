"""Convert a local Gen-37 probability archive into a review-only editable STEP."""

import argparse
import os
import re
from pathlib import Path
import tempfile

import numpy as np

from . import organic16 as o, organic37, organic37_field
from .organic16_mesh import check


def fit(probability, center, span, budget=768):
    p = np.asarray(probability, float)
    if p.shape == (32, 32, 32):
        # Piecewise-constant upsampling keeps the original cell boundaries.
        p = p.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    return organic37.infer(organic37_field.contour(p, center, span), budget)


def archive(source):
    with np.load(source, allow_pickle=False) as data:
        fields = {
            "advisory_only",
            "probability_zxy",
            "center_mm",
            "span_mm",
            "available_xyz",
            "weights_sha256",
        }
        check(
            set(data.files) == fields and len(data.files) == len(fields), "invalid archive fields"
        )
        check(data["advisory_only"].item() is True, "expected advisory field")
        digest = data["weights_sha256"].item()
        check(
            isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
            "invalid checkpoint digest",
        )
        p = data["probability_zxy"]
        cameras = data["available_xyz"]
        check(cameras.shape == (3,) and cameras.dtype == bool, "invalid camera mask")

        decision = dict(
            review_required=True,
            source=o.digest(source.read_bytes()),
            weights=digest,
            available_xyz=cameras.tolist(),
            side=len(p),
        )
        return p, data["center_mm"], data["span_mm"], decision


def convert(source, output, budget=768):
    check(not output.exists(), "choose a fresh output folder")
    p, center, span, decision = archive(source)
    recipe = fit(p, center, span, budget)
    decision.update(candidate="predicted_cage", predicted_tunnels=recipe["tunnels"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir(mode=0o700)
        organic37.export(recipe, stage / "part.step")
        o.write(stage / "recipe.json", recipe)
        o.write(stage / "decision.json", decision)
        stage.rename(output)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=768)
    args = parser.parse_args()
    os.umask(0o077)
    print(convert(**vars(args)))
