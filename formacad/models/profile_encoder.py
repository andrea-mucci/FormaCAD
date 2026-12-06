"""Check channel evidence in the fitted shell and resolve short reviewed follow-ups."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

import formacad.models.channel_encoder as channel_encoder_module
import formacad.models.channel_edits as channel_edits_module
from formacad.data.mesh_io import check


def channels(draft, arrays):
    """Undo the fitted deformation and require direct evidence for every bore."""
    p, normals = (np.asarray(arrays[k], float) for k in ("points_mm", "normals"))
    check(
        p.shape == normals.shape
        and p.ndim == 2
        and p.shape[1] == 3
        and np.isfinite(p).all()
        and np.isfinite(normals).all(),
        "invalid samples",
    )
    z = p[:, 2] / draft["height_mm"]
    wave = np.sin(np.pi * z)
    xy = (p[:, 0] + 1j * p[:, 1] / draft["aspect"]) / draft["radius_mm"] - draft["bend"] * wave
    xy *= np.exp(-1j * z * draft["twist"]) / (1 + draft["waist"] * wave)
    wall = (np.abs(normals[:, 2]) < 0.999) & (np.abs(xy) < 0.72)
    floor = (normals[:, 2] > 0.99999) & (z > 0.05) & (z < 0.4)
    if wall.sum() < 16:
        return draft, "insufficient interior samples"
    candidates = []
    for n in range(1, 4):
        centers = (0 if n == 1 else 0.4) * np.exp(2j * np.pi * np.arange(n) / n)
        d = np.abs(xy[:, None] - centers)
        labels = d.argmin(1)
        distances = d.min(1)
        radius = float(np.median(distances[wall]))
        if not 0.05 <= radius <= (0.6 if n == 1 else 0.25):
            continue
        residual = np.abs(distances - radius)
        if np.quantile(residual[wall], 0.9) > 0.025:
            continue
        opened = []
        for i in range(n):
            local = labels == i
            side = local & wall & (residual < 0.025)
            # Even the shallowest allowed blind floor lies above this band.
            bottom = np.count_nonzero(side & (z < 0.045))
            cap = np.count_nonzero(local & floor & (distances <= radius + 0.01))
            if side.sum() < 8 or bool(bottom) == bool(cap):
                break
            opened.append(bool(bottom))
        if len(opened) != n or opened != sorted(opened, reverse=True):
            continue
        updated = dict(draft, channels=n, through=sum(opened), bore_fraction=radius)
        if floor.any() and not all(opened):
            updated["floor_fraction"] = float(np.median(z[floor]))
        candidates.append(updated)
    if len(candidates) != 1:
        return draft, "incomplete or conflicting channel evidence"
    return candidates[0], "supported"


def digest(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest()


def followup(instruction, recipe, previous):
    """Bind a reversible one-step operation to the exact reviewed recipe."""
    text = " ".join(instruction.lower().strip().rstrip(".!?").split())
    if text not in ("undo", "undo that", "one more", "another one"):
        return None
    ask = dict(status="ask", reason="specify which channel change to make")
    if (
        not previous
        or previous.get("status") != "proposal"
        or previous.get("after") != digest(recipe)
    ):
        return ask
    before = previous.get("previous_through")
    current = recipe["through"]
    if type(before) is not int or not 0 <= before <= recipe["channels"] or before == current:
        return ask
    if previous.get("before") != digest(dict(recipe, through=before)):
        return ask
    target = before if text.startswith("undo") else current + int(np.sign(current - before))
    if not 0 <= target <= recipe["channels"]:
        return ask
    return dict(
        status="proposal",
        action="undo" if text.startswith("undo") else "continue",
        predicted_through=target,
        review_required=True,
    )


def edit(bundle, source, instruction, output, step=False):
    record = json.loads((source / "record.json").read_text())
    path = source / "decision.json"
    previous = json.loads(path.read_text()) if path.exists() else None

    def propose(arrays, r):
        decision = followup(instruction, r, previous)
        if decision is None:
            decision = channel_encoder_module.predict(bundle, arrays, instruction, r)
        if decision["status"] == "proposal":
            revised = dict(r, through=decision["predicted_through"])
            decision.update(before=digest(r), after=digest(revised), previous_through=r["through"])
        return decision

    with np.load(source / "observations.npz", allow_pickle=False) as arrays:
        return channel_edits_module.validated_edit(record, arrays, output, step, propose)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "source", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--step", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            edit(
                channel_encoder_module.load(args.weights),
                args.source,
                args.instruction,
                args.output,
                args.step,
            )
        )
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"j": "channel_encoder_module", "m": "channel_edits_module"}
)
