"""Compare an editable proposal and a contour refit against a complete source mesh."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from . import loft19, loft19_eval, organic16, organic20, sections20
from .organic16_mesh import BINARY_LIMIT, check, inspect


def validate_frame(recipe):
    loft19.validate(recipe)
    frame = recipe.get("source")
    check(isinstance(frame, dict), "missing source frame")
    order = frame.get("local_order")
    check(
        isinstance(order, list)
        and all(type(i) is int for i in order)
        and sorted(order) == [0, 1, 2],
        "invalid frame axes",
    )
    origin = np.asarray(frame.get("origin_in_permuted_mm"), dtype=float)
    check(origin.shape == (3,) and np.isfinite(origin).all(), "invalid origin")


def recover(source, proposal, output, *, threshold=0.65, axis="z", native=False):
    output = Path(output)
    check(not output.exists(), "choose a fresh output")
    check(0 <= threshold <= 1 and axis in ("x", "y", "z"), "invalid recovery settings")
    mesh = loft19.read(source)
    # A failed refit can still leave the proposal eligible. Validate before either path.
    inspect(mesh, limit=BINARY_LIMIT)
    path = Path(proposal)
    recipe = json.loads(
        organic16.blob(path.parent, path.name, 2 * 1024**2), object_pairs_hook=organic16.unique
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "recovery"
        stage.mkdir()
        candidates, frames, recipes = {}, {}, {}
        for name in ("proposal", "refit"):
            row = candidates[name] = {}
            try:
                r = (
                    recipe
                    if name == "proposal"
                    else organic20.fit(mesh, axis=axis, sections=13, sides=32)
                )
                validate_frame(r)
                loft19.export(r, stage / name)
                frames[name] = sections20.world(stage / name)
                recipes[name] = r
                row["step_reopened"] = True
            except OSError:
                raise
            except Exception as exc:
                # OCCT exposes several independent native exception types at this boundary.
                row["failure"] = f"{type(exc).__name__}: {exc}"[:240]
        scores = {}
        if frames:
            try:
                scores = loft19_eval.compare(mesh, frames, resolution=160)
            except ValueError as exc:
                # Never compare measurements made on different grids.
                for name in frames:
                    candidates[name]["failure"] = str(exc)[:240]
        for name, score in scores.items():
            check(0 <= score["iou"] <= 1, "invalid overlap score")
            candidates[name].update(score)
        best = max(scores, key=lambda key: scores[key]["iou"], default=None)
        ready = best is not None and scores[best]["iou"] >= threshold
        if native and ready:
            loft19.export(recipes[best], stage / "native", native=True)
        report = dict(
            schema="formacad.private.recovery21.v1",
            scope="Full mesh assisted. Sampled material overlap in source coordinates. Inspect local detail and wall thickness before use.",
            resolution=160,
            axis=axis,
            threshold=threshold,
            candidates=candidates,
            action="propose" if ready else "ask",
            candidate=best if ready else None,
            review_required=True,
            question=None
            if ready
            else "Can you check alignment and provide a cleaner closed mesh or identify the main loft axis?",
        )
        organic16.write(stage / "decision.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--axis", choices=list("xyz"), default="z")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--native", action="store_true")
    os.umask(0o077)
    print(json.dumps(recover(**vars(parser.parse_args())), indent=2))
