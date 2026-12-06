"""Apply a learned opening edit to recovered section geometry, preserving the outside."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

import formacad.models.edit_generator as edit_generator_module
import formacad.kernel.loft as loft_module
import formacad.data.edit_sources as edit_sources_module
from formacad.data.sources import write
from formacad.data.mesh_io import BINARY_LIMIT, check, targets


def confirm(text, predicted):
    # Independent guard. Never silently substitute a keyword-derived operation.
    tokens = edit_generator_module.words(text)
    expected = [
        kind
        for kind, group in zip(
            edit_generator_module.KINDS, edit_generator_module.PHRASES, strict=True
        )
        if any(tokens == edit_generator_module.words(phrase) for phrase in group)
    ]
    check(expected == [predicted], "requested and predicted opening disagree or edit is missing")


def learned_ratio(proposal):
    outer, inner = loft_module.validate(proposal)
    # The learned decoder scales each matching XY radius about its own frame origin.
    ratio = float(np.linalg.norm(inner) / np.linalg.norm(outer[proposal["floor_index"] :]))
    check(0 < ratio < 1, "invalid predicted opening ratio")
    return ratio


def floor_level(r):
    # Preserve a recovered floor. Otherwise choose a nearby existing section
    # to avoid changing polygon correspondence or exceeding the section budget.
    if r["floor_index"]:
        return r["floor_index"]
    if len(r["levels"]) == 2:
        first, second = np.asarray(r["outer"])
        r["outer"].insert(1, (first + 0.12 * (second - first)).tolist())
        r["levels"].insert(1, 0.12)
    return 1 + int(np.argmin(abs(np.asarray(r["levels"][1:-1]) - 0.12)))


def extend(inner, opening_outer, lower_outer, circles):
    """Carry the first observed opening into a lower exterior section."""
    if circles:
        factor = lower_outer[2] / opening_outer[2]
        result = lower_outer.copy()
        result[:2] += factor * (inner[:2] - opening_outer[:2])
        result[2] = factor * inner[2]
        return result
    # Corresponding exterior nodes give the best affine map to this lower level.
    src = np.column_stack((opening_outer, np.ones(len(opening_outer))))
    transform, _, rank, _ = np.linalg.lstsq(src, lower_outer, rcond=None)
    check(rank == 3, "cannot extend this opening")
    return np.column_stack((inner, np.ones(len(inner)))) @ transform


def revise(base, operation, ratio=None):
    """Edit one opening, preserving measured contours wherever available."""
    loft_module.validate(base)
    check(operation in edit_generator_module.KINDS, "unknown operation")
    check(len(base["openings"]) <= 1, "multiple openings need individual selection")
    r = deepcopy(base)
    r["openings"] = []
    r["floor_index"] = floor_level(r) if operation == "cavity" else 0
    if operation != "solid" and base["openings"]:
        old = base["floor_index"]
        new = r["floor_index"]
        outer = np.asarray(r["outer"], dtype=float)
        inner = np.asarray(base["openings"][0], dtype=float)
        if len(base["levels"]) == 2 and new:
            inner = np.insert(inner, 1, inner[0] + r["levels"][1] * (inner[1] - inner[0]), axis=0)
        extra = [
            extend(inner[0], outer[old], outer[i], r["schema"] == loft_module.CIRCLES).tolist()
            for i in range(new, old)
        ]
        r["openings"] = [extra + inner[max(0, new - old) :].tolist()]
    elif operation != "solid":
        check(ratio is not None and 0 < ratio < 1, "missing or invalid opening ratio")
        outer = np.asarray(r["outer"], dtype=float)[r["floor_index"] :]
        inner = outer.copy()
        if r["schema"] == loft_module.CIRCLES:
            inner[:, 2] *= ratio
        else:
            centers = outer.mean(axis=1, keepdims=True)
            inner = centers + (outer - centers) * ratio
        r["openings"] = [inner.tolist()]
    loft_module.validate(r)
    return r


def apply(model, arrays, base, text):
    proposal, report = edit_generator_module.generate(model, arrays, text)
    op = report["operation"]
    confirm(text, op)
    ratio = None if op == "solid" or base["openings"] else learned_ratio(proposal)
    recipe = revise(base, op, ratio)
    return recipe, dict(
        prediction=report,
        opening_scale=ratio,
        floor_mm=recipe["height_mm"] * recipe["levels"][recipe["floor_index"]],
        scope="Existing sections are retained where possible. A new opening uses the predicted scale. Review floor height, wall clearance and any extrapolated sections.",
    )


def run(source, weights, text, output, native=False, sections=13, sides=32):
    tri = loft_module.read(source)
    _, arrays = targets(tri, limit=BINARY_LIMIT)
    base = edit_sources_module.fit(tri, sections=sections, sides=sides)
    recipe, report = apply(edit_generator_module.load(weights), arrays, base, text)
    report.update(
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
    )
    check(not output.exists(), "choose a fresh output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        report["checks"] = loft_module.export(recipe, stage, native)
        write(stage / "before.json", base)
        write(stage / "edit.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--sections", type=int, default=13)
    parser.add_argument("--sides", type=int, default=32)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(args)), indent=2))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {"net": "edit_generator_module", "loft": "loft_module", "organic20": "edit_sources_module"},
)
