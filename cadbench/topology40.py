"""Review a registered single-shell capture with protected axial openings."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi
import torch

from . import aperture39, organic16 as o, refine39 as r, refine39_guard
from .intake38 import betti
from .organic16_mesh import check


def shadows(cameras):
    """Resample measured silhouettes at grid centers in increasing XYZ axis order."""
    check(len(cameras) == 3, "expected three camera slots")
    for axis, image in enumerate(cameras):
        if image is None:
            continue
        image = np.asarray(image, float)
        check(
            image.ndim == 2
            and 1 <= len(image) <= 1024
            and image.shape[1] == len(image)
            and (np.isfinite(image) | np.isneginf(image)).all(),
            "invalid depth image",
        )
        idx = ((np.arange(64) + 0.5) * len(image) / 64).astype(int)
        yield axis, np.isfinite(image[np.ix_(idx, idx)])


def shafts(cameras):
    """Keep every ray through an enclosed silhouette opening empty."""
    xyz = np.zeros((64,) * 3, bool)
    for axis, mask in shadows(cameras):
        labels, _ = aperture39.holes(mask)
        xyz |= np.expand_dims(labels > 0, axis)
    return xyz.transpose(2, 0, 1)


def correspondence(mask, observations):
    xyz = mask.transpose(1, 2, 0)
    return {"xyz"[axis]: aperture39.match(shadow, xyz.any(axis)) for axis, shadow in observations}


def anchor(adaptive, clear):
    # Dampen small oscillations. Pad before closing to keep the box faces.
    smooth = ndi.gaussian_filter(adaptive.astype(float), 1.1, mode="nearest")
    solid = ndi.binary_closing(np.pad(smooth >= 0.5, 2, mode="edge"))[2:-2, 2:-2, 2:-2]
    solid &= ~clear
    labels, count = ndi.label(solid)
    check(count > 0, "no supported shell after opening protection")
    keep = labels == (1 + np.bincount(labels.ravel())[1:].argmax())
    filled = ndi.binary_fill_holes(keep, structure=np.ones((3,) * 3, bool))
    check(not (filled & clear).any(), "blocked protected opening")
    return filled, dict(
        fragments_removed=int(count - 1),
        cells_removed=int((solid & ~keep).sum()),
        cavity_cells_filled=int((filled & ~keep).sum()),
    )


def project(adaptive, cameras):
    """Requires one connected material body with no enclosed cavities."""
    check(
        adaptive.shape == (64,) * 3
        and np.isfinite(adaptive).all()
        and ((adaptive >= 0) & (adaptive <= 1)).all(),
        "expected 64³ probabilities",
    )
    clear = shafts(cameras)
    seed, audit = anchor(adaptive, clear)
    target = np.where(clear, 0.0, adaptive)
    result = refine39_guard.guard(seed.astype(float), target)
    solid = result >= 0.5
    counts = betti(solid)
    check(counts[0] == 1 and counts[2] == 0 and not solid[clear].any(), "invalid shell")
    views = correspondence(solid, shadows(cameras))
    return result, dict(
        **audit,
        private=True,
        review_required=True,
        assumption="single_connected_material_no_enclosed_cavities",
        counts=counts,
        adaptive_counts=betti(adaptive >= 0.5),
        changed_cells=int((solid != (adaptive >= 0.5)).sum()),
        protected_cells=int(clear.sum()),
        observed_openings=views,
        conflicting_views=[k for k, v in views.items() if v["missed"] or v["extra"]],
    )


def export(weights, observations, output):
    check(not output.exists(), "choose a fresh output folder")
    before = [o.digest(p.read_bytes()) for p in (weights, observations)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "review"
        stage.mkdir(mode=0o700)
        # Compute both fields from the same capture. Never accept mismatched external pairs.
        r.export(weights, observations, stage / "adaptive.npz")
        with (
            np.load(observations, allow_pickle=False) as f,
            np.load(stage / "adaptive.npz", allow_pickle=False) as raw,
        ):
            cameras = [f.get("depth_" + a) for a in "xyz"]
            result, audit = project(raw["probability_zxy"], cameras)
            r.archive(
                stage / "projected.npz",
                result,
                f["center_mm"],
                f["span_mm"],
                [v is not None for v in cameras],
                before[0],
            )
        check(
            before == [o.digest(p.read_bytes()) for p in (weights, observations)], "input changed"
        )
        o.write(stage / "review.json", dict(**audit, weights=before[0], capture=before[1]))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "observations", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--single-shell",
        action="store_true",
        required=True,
        help="Confirm one material component and no enclosed cavities",
    )
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    export(args.weights, args.observations, args.output)
