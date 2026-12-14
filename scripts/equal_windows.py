"""Half-pitch V4 specialist with the exact native V2 physical crop.

Use --temporary on a fresh synthetic worker. Use --verify after returning
only specialist/windows.json, specialist/V4.json and specialist/V4.pt.
Evaluation requests fresh sensor rays at continuously fitted locations.
It cannot recover them by magnifying the original coarse images.
"""

import argparse
from collections import Counter, defaultdict
import fcntl
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from formacad.data import private_io
from formacad.eval import resolution
from formacad.kernel.axial_program import require
from formacad.models import checkpoint, opening_specialist as specialist
from formacad.solvers import opening_choice, surface_fit
from scripts import check_readability as common, fine_windows, train_specialist, window_examples

ZOOM = 2
SIDE = 32 * ZOOM
MISSING = -65504.0


def _grid(windows):
    # V2 casts the fitted position to float32 *before* choosing the native pixel.
    # Split each of its 32 cells into two. Rounding the position on the finer
    # grid first would shift the edges by half a native pixel for some centres.
    xy = np.array([(w.x, w.y) for w in windows], dtype=np.float32)
    span = np.asarray([w.span for w in windows], dtype=np.float32)
    anchor = np.floor(xy)
    starts = ZOOM * (anchor.astype(np.int64) - 15)
    return starts, np.column_stack((xy - anchor - 0.5, span))


def render(mesh, frame, windows):
    """Simulate a local half-pitch scan. Only the simulator sees the posed mesh."""
    tri = np.asarray(mesh, dtype=float)
    center = np.asarray(frame["center_mm"], dtype=float)
    pitch = float(frame["pitch_mm"]) / ZOOM
    require(
        tri.ndim == 3
        and tri.shape[1:] == (3, 3)
        and len(tri)
        and np.isfinite(tri).all()
        and center.shape == (3,)
        and np.isfinite(center).all()
        and 0 < pitch < np.inf
        and windows,
        "invalid local acquisition",
    )
    starts, meta = _grid(windows)
    views = np.asarray([w.view for w in windows], dtype=np.int64)
    depth = fine_windows._raster(tri - center, pitch, views, starts, SIDE, 128 * ZOOM)
    depth[views >= 3] = depth[views >= 3, ::-1]
    mask = np.isfinite(depth)
    depth[~mask] = 0
    return depth.astype(np.float32), mask, meta


def acquire(mesh, frame, windows, *, seed, sigma, dropout, condition="ordinary"):
    """Match the coarse noise and dropout settings with fresh independent local draws."""
    require(
        0 <= sigma <= 0.8 and 0 <= dropout < 1 and condition in ("ordinary", "correlated", "patch"),
        "invalid exposure",
    )
    depth, mask, meta = render(mesh, frame, windows)
    pitch = float(frame["pitch_mm"])
    rng = np.random.default_rng([63, 4, *np.atleast_1d(seed).tolist()])
    for rays, seen in zip(depth, mask, strict=True):
        fine_windows._expose(rays, seen, rng, pitch / ZOOM, sigma, dropout, condition)
    image = fine_windows._normalize(depth, mask, meta, pitch, samples_per_pixel=ZOOM)
    return image, meta


class Capture(NamedTuple):
    indices: tuple
    image: np.ndarray
    meta: np.ndarray


def capture(obs, code, tilt, posed_mesh, seed, *, sigma, dropout):
    """Locate every window from the draft alone, then acquire noisy rays."""
    frame = dict(center_mm=obs["center_mm"], pitch_mm=float(obs["pitch_mm"]))
    windows = specialist.locations(code, frame["center_mm"], frame["pitch_mm"], tilt)
    if not windows:
        return Capture((), np.empty((0, 4, SIDE, SIDE), "f4"), np.empty((0, 3), "f4"))
    image, meta = acquire(posed_mesh, frame, windows, seed=seed, sigma=sigma, dropout=dropout)
    return Capture(tuple(w.index for w in windows), image, meta)


class HalfPitch(specialist.Specialist):
    """V2 trainable layers and native-unit spatial features on twice as many samples."""

    def __init__(self, variant="V4"):
        require(variant == "V4", "expected V4")
        super().__init__("V2")
        self.variant = variant

    def forward(self, image, meta):
        require(image.shape[-2:] == (SIDE, SIDE), "expected a half-pitch capture")
        if image.shape[1] == 2:
            # Decoding packed training windows on the GPU halves host memory and transfer.
            valid = image != MISSING
            image = torch.stack((image.masked_fill(~valid, 0), valid), dim=2).flatten(1, 2)
        dx, dy, span = meta.float().unbind(1)
        offset = (torch.arange(SIDE, device=image.device) - (SIDE - 1) / 2) / ZOOM
        size = span[:, None, None].clamp_min(0.5)
        x = (offset[None, None, :] - dx[:, None, None]) / size
        y = (offset[None, :, None] - dy[:, None, None]) / size
        radius = (x.square() + y.square()).sqrt()
        coords = torch.stack(torch.broadcast_tensors(x, y, radius, size / 16), 1)
        return self.classifier(torch.cat((image.float(), coords), 1).clamp(-8, 8))


def load(path, device="cpu"):
    model, _ = checkpoint.restore(
        path, HalfPitch, schema=specialist.SCHEMA, variant="V4", classes=specialist.CLASSES
    )
    return model.to(device)


@torch.inference_mode()
def predict(model, capture):
    """Only ray features, fitted offsets/spans and pattern membership cross this boundary."""
    if not capture.indices:
        return {}
    device = next(model.parameters()).device
    logits = model(
        torch.from_numpy(capture.image).to(device), torch.from_numpy(capture.meta).to(device)
    )
    groups = defaultdict(list)
    for index, row in zip(capture.indices, logits.softmax(-1).cpu().numpy(), strict=True):
        groups[index].append(row)
    return {
        i: dict(zip(specialist.CLASSES, np.mean(rows, axis=0).tolist(), strict=True))
        for i, rows in groups.items()
    }


def _pack(mesh, frame, windows, **settings):
    image, meta = acquire(mesh, frame, windows, **settings)
    depth, valid = image[:, ::2].astype("<f2"), image[:, 1::2]
    require(not (depth == MISSING).any(), "reserved lossless mask code in valid measurements")
    depth[valid == 0] = MISSING
    return depth, meta


def _annotation(windows, labels):
    return window_examples.annotation_digest(dict(labels=labels, meta=_grid(windows)[1]))


V4 = fine_windows.Protocol("V4", ZOOM, SIDE, "V4", 2, _pack, _annotation, load)


def compare(truth, code, pitch, v2_probabilities, v4_probabilities):
    """Score paired type predictions after one type-blind match on continuous drafts.

    Every true operation counts once, including unmatched operations and a
    missing draft. Found is location matched. Other and none cannot be right.
    """

    def correct(predictions, index, kind):
        if index is None:
            return 0
        scores = predictions[index] if index in predictions else predictions[str(index)]
        return int(max(specialist.CLASSES, key=scores.__getitem__) == kind)

    matches = dict(specialist._matches(truth, code))
    bins = defaultdict(Counter)
    for i, block in surface_fit._blocks(truth):
        row = block[0]
        j = matches.get(i)
        kind = row[0]
        a = correct(v2_probabilities, j, kind)
        b = correct(v4_probabilities, j, kind)
        counts = dict(
            n=1,
            found=int(j is not None),
            network=int(j is not None and code[j][0] == kind),
            V2=a,
            V4=b,
            V2_only=a * (1 - b),
            V4_only=b * (1 - a),
        )
        size = resolution.opening_bin(resolution.minor_span(row) / pitch)
        sizes = [size, "all"]
        if size in ("4-6", "6-8"):
            sizes.append("4-8")
        for group in (opening_choice.family(kind), "all"):
            for key in sizes:
                bins[group + "/" + key].update(counts)
    return dict(bins)


def combine(case_bins):
    """Sum paired results for any group of attempts. Empty strata report all zeros."""
    bins = {
        group + "/" + key: Counter(n=0, found=0, network=0, V2=0, V4=0, V2_only=0, V4_only=0)
        for group in ("all", "step", "flat/point", "through", "slot", "pocket")
        for key in ("all", "<4", "4-6", "6-8", "4-8", "8-12", "12-16", "16+")
    }
    for case in case_bins:
        for key, counts in case.items():
            bins[key].update(counts)
    return bins


def verify(root, path, *, paired=None):
    """Bind all copied receipts and optionally compare original V2 ordered annotations."""
    fine_windows.verify(root, path, protocol=V4)
    if paired is not None:
        previous = private_io.read_unique(paired)
        current = private_io.read_unique(root / "specialist/windows.json")
        require(
            previous["crops"] == current["crops"]
            and previous["counts"] == current["counts"]
            and previous["annotations"] == [p["annotations"] for p in current["proofs"]],
            "different V2/V4 training annotations",
        )
        print("verified matched V2/V4 annotations", len(current["proofs"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path, help="synthetic crops.npz from window_examples.export")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--temporary", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--paired", type=Path, help="local V2 regenerated.json for offline comparison"
    )
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.verify:
        require(not args.train, "offline verification only")
        verify(args.root, args.path, paired=args.paired)
        return
    require(
        args.paired is None and bool(os.environ.get("RUNPOD_POD_ID")) and args.workers > 0,
        "requires a temporary Pod with synthetic crops only",
    )
    folder = args.root / "specialist"
    common.folder(folder)
    require(
        not (args.root / "selection.json").exists() and not (folder / "V4.pt").exists(),
        "need an independent V4 worker",
    )
    with (folder / "training.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (folder / "windows.json").exists():
            fine_windows.prepare(args.root, args.path, args.workers, protocol=V4)
        fine_windows.verify(args.root, args.path, protocol=V4, trained=False)
        if args.train:
            torch.cuda.set_per_process_memory_fraction(
                min(0.7, 5_800_000_000 / torch.cuda.get_device_properties(0).total_memory)
            )
            train_specialist.train(
                args.root, "V4", shape=(V4.channels, SIDE, SIDE), factory=HalfPitch, restore=load
            )
            verify(args.root, args.path)


if __name__ == "__main__":
    main()
