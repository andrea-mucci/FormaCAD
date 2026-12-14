"""Conditional B2 V3 acquisition from a separately supplied scan mesh.

Keep 32 x 32 samples and the V2 classifier. Quarter pitch covers eight
original pixels per side. These are fresh rays and a new sensor protocol.
The ordinary 128² image cannot serve as a substitute for a scan mesh.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
from typing import Callable, NamedTuple

from numba import njit
import numpy as np
from scipy import ndimage
import torch

from formacad.data import private_io, programs, readable, unsupported_shapes
from formacad.eval import scan_frame
from formacad.kernel.axial_program import require
from formacad.models import opening_specialist as specialist
from scripts import check_readability as common, train_specialist as training, window_examples

SIDE = 32
ZOOM = 4


@njit(cache=True)
def _raster(triangles, pitch, views, starts, side, frame=512):
    """Both depth extrema in one barycentric pass per requested crop only."""
    depth = np.full((len(views), 2, side, side), -np.inf)
    center = (frame - 1) / 2
    for k, view in enumerate(views):
        axis = view % 3
        i, j = (axis + 1) % 3, (axis + 2) % 3
        x0, y0 = starts[k]
        for tri in triangles:
            x = tri[0, i] / pitch + center - x0
            y = tri[0, j] / pitch + center - y0
            x1 = tri[1, i] / pitch + center - x0
            y1 = tri[1, j] / pitch + center - y0
            x2 = tri[2, i] / pitch + center - x0
            y2 = tri[2, j] / pitch + center - y0
            left = int(np.ceil(max(0.0, -x0, min(x, x1, x2))))
            right = int(np.floor(min(side - 1, frame - 1 - x0, max(x, x1, x2))))
            low = int(np.ceil(max(0.0, -y0, min(y, y1, y2))))
            high = int(np.floor(min(side - 1, frame - 1 - y0, max(y, y1, y2))))
            if right < left or high < low:
                continue
            a, b, d, e = x1 - x, y1 - y, x2 - x, y2 - y
            determinant = a * e - b * d
            if abs(determinant) < 1e-14:
                continue
            z = tri[0, axis]
            c, f = tri[1, axis] - z, tri[2, axis] - z
            for row in range(low, high + 1):
                for col in range(left, right + 1):
                    u = ((col - x) * e - (row - y) * d) / determinant
                    v = ((row - y) * a - (col - x) * b) / determinant
                    if u >= -1e-10 and v >= -1e-10 and u + v <= 1 + 1e-10:
                        hit = z + u * c + v * f
                        depth[k, 0, row, col] = max(depth[k, 0, row, col], hit)
                        depth[k, 1, row, col] = max(depth[k, 1, row, col], -hit)
    return depth


def render(mesh, obs, windows, *, pad=0):
    """Render signed distances facing outwards in entry, opposite order."""
    triangles = np.asarray(mesh, dtype=float)
    pitch = float(obs["pitch_mm"]) / ZOOM
    require(
        triangles.ndim == 3
        and triangles.shape[1:] == (3, 3)
        and len(triangles)
        and np.isfinite(triangles).all()
        and 0 < pitch < np.inf,
        "invalid scan mesh or pitch",
    )
    require(windows and 0 <= pad <= SIDE, "invalid fine crop")
    xy = np.array([(w.x, w.y) for w in windows])
    fine = (xy + 0.5) * ZOOM - 0.5
    starts = np.floor(fine).astype(np.int64) - 15 - pad
    views = np.asarray([w.view for w in windows])
    depth = _raster(triangles - obs["center_mm"], pitch, views, starts, SIDE + 2 * pad, 512)
    depth[views >= 3] = depth[views >= 3, ::-1]
    mask = np.isfinite(depth)
    depth[~mask] = 0
    span = ZOOM * np.asarray([w.span for w in windows])
    meta = np.column_stack((fine - np.floor(fine) - 0.5, span))
    return depth.astype(np.float32), mask, meta.astype(np.float32)


def _misregister(depth, mask, rng, pitch):
    angle = np.deg2rad(rng.uniform(-0.3, 0.3))
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    axis = rng.uniform(0, 2 * np.pi)
    translation = rng.uniform(0, 0.4) * np.array([np.cos(axis), np.sin(axis)]) / pitch
    centre = (np.array(mask.shape) - 1) / 2
    offset = centre - rotation @ (centre + translation)
    support = ndimage.affine_transform(mask.astype(float), rotation, offset, order=1)
    values = ndimage.affine_transform(depth, rotation, offset, order=1)
    mask[:] = support >= 0.5
    depth[:] = np.divide(values, support, out=np.zeros_like(values), where=mask)


def _expose(depth, mask, rng, pitch, sigma, dropout, condition):
    """Keep the per-ray noise and loss laws, drawing damage on each new sensor crop."""
    support = mask.copy()
    programs._drop(mask, dropout, rng)
    for values, valid, clean in zip(depth, mask, support, strict=True):
        if not valid.any():
            continue
        if condition == "correlated":
            field = ndimage.gaussian_filter(rng.normal(size=valid.shape), 2)[valid]
            values[valid] += (field - field.mean()) * sigma / max(field.std(), 1e-8)
        else:
            values[valid] += rng.normal(0, sigma, valid.sum())
        if condition == "patch":
            points = np.argwhere(valid)
            centre = points[rng.integers(len(points))]
            count = round(len(points) * rng.uniform(0.051, 0.149))
            order = np.argsort(np.sum((points - centre) ** 2, axis=1), kind="stable")
            valid[tuple(points[order[:count]].T)] = False
        elif condition == "eroded":
            valid &= ndimage.binary_erosion(clean)
        elif condition == "spikes":
            ids = rng.choice(np.flatnonzero(valid), round(valid.sum() * 0.005), replace=False)
            values.flat[ids] += rng.uniform(2, 5, len(ids)) * rng.choice([-1, 1], len(ids))
        elif condition == "bias":
            field = ndimage.gaussian_filter(rng.normal(size=valid.shape), 12)[valid]
            values[valid] += rng.uniform(-0.4, 0.4) + (field - field.mean()) * 0.25 / max(
                field.std(), 1e-8
            )
        values[~valid] = 0
        if condition == "misregistration":
            _misregister(values, valid, rng, pitch)


def acquire(mesh, obs, windows, *, seed, sigma, dropout, condition="ordinary"):
    """Return V2-compatible inputs from the scan, without scoring data or CAD labels.

    Tilt is already in the supplied mesh. Introduce halos only for defects
    that need neighbours beyond the crop. Each scan head moves independently.
    """
    require(
        condition
        in (
            "ordinary",
            "tilt",
            "patch",
            "correlated",
            "misregistration",
            "eroded",
            "spikes",
            "bias",
        ),
        "unknown acquisition condition",
    )
    require(0 <= sigma <= 0.8 and 0 <= dropout < 1, "invalid capture settings")
    pitch = float(obs["pitch_mm"]) / ZOOM
    pad = (
        int(np.ceil(0.4 / pitch)) + 2
        if condition == "misregistration"
        else int(condition == "eroded")
    )
    depth, mask, meta = render(mesh, obs, windows, pad=pad)
    rng = np.random.default_rng([62, 3, *np.atleast_1d(seed).tolist()])
    for rays, valid in zip(depth, mask, strict=True):
        _expose(rays, valid, rng, pitch, sigma, dropout, condition)
    if pad:
        depth, mask = [arr[..., pad:-pad, pad:-pad] for arr in (depth, mask)]
    return _normalize(depth, mask, meta, pitch), meta


def _normalize(depth, mask, meta, pitch, *, samples_per_pixel=1):
    """Pitch, centre offset and span use the same pixel units throughout."""
    # Same ring normalization and lower median convention as specialist.native.
    side = depth.shape[-1]
    y, x = (np.indices((side, side)) - (side - 1) / 2) / samples_per_pixel
    for pair, valid, (dx, dy, span) in zip(depth, mask, meta, strict=True):
        outside = (x - dx) ** 2 + (y - dy) ** 2 > (span / 2) ** 2
        for rays, seen in zip(pair, valid, strict=True):
            support = rays[seen & outside]
            if not len(support):
                support = rays[seen]
            if len(support):
                middle = (len(support) - 1) // 2
                baseline = np.partition(support, middle)[middle]
                rays[seen] = (rays[seen] - baseline) / max(0.1, span * pitch)
    return np.stack((depth, mask), axis=2).reshape(-1, 4, side, side)


@torch.inference_mode()
def predict(model, obs, code, tilt=None, *, mesh, seed, sigma, dropout, condition="ordinary"):
    windows = specialist.locations(code, obs["center_mm"], float(obs["pitch_mm"]), tilt)
    if not windows:
        return {}
    image, meta = acquire(
        mesh, obs, windows, seed=seed, sigma=sigma, dropout=dropout, condition=condition
    )
    device = next(model.parameters()).device
    scores = model(torch.from_numpy(image).to(device), torch.from_numpy(meta).to(device))
    groups = defaultdict(list)
    for window, row in zip(windows, scores.softmax(-1).cpu().numpy(), strict=True):
        groups[window.index].append(row)
    return {
        i: dict(zip(specialist.CLASSES, np.mean(rows, axis=0).tolist(), strict=True))
        for i, rows in groups.items()
    }


def _settings(seed, device):
    """Replay the original sensor's per-design draws on its original device.

    Advance past the two missing-ray key tensors and Gaussian draws to keep
    the exact defect assignments. No image or mesh is rendered here.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    draws = torch.rand((2, training.SHARD), device=device, generator=generator)
    scratch = torch.empty((training.SHARD, 6, 128, 128), device=device)
    for _ in range(2):
        scratch.uniform_(generator=generator)
    scratch.normal_(generator=generator)
    modes = torch.rand(training.SHARD, device=device, generator=generator)
    return torch.stack((0.05 + 0.45 * draws[0], 0.02 + 0.13 * draws[1], modes), 1).cpu().numpy()


def _descriptors(path):
    """The worker receives only ordered training crop descriptors."""
    with np.load(path, allow_pickle=False) as archive:
        require(
            set(archive.files) == {"locations", "indices", "counts", "noise"}, "unexpected payload"
        )
        locations, indices, counts, seeds = (
            archive[key] for key in ("locations", "indices", "counts", "noise")
        )
    plan = list(window_examples.plan())
    require(
        counts.shape == seeds.shape == (len(plan),)
        and locations.dtype == np.dtype("<f8")
        and indices.dtype == np.uint8
        and indices.shape == (3, len(locations))
        and counts.dtype.kind in "iu"
        and np.all(counts > 0)
        and counts.sum() == len(locations)
        and seeds.dtype == np.int64
        and np.all(seeds >= 0),
        "invalid synthetic release",
    )
    begin = 0
    for number, (start, other) in enumerate(plan):
        end = begin + int(counts[number])
        coords, ids = locations[begin:end], indices[:, begin:end]
        seed = int(seeds[number])
        owners, windows, labels = window_examples.restore(coords, ids)
        require(
            np.all(np.diff(owners) >= 0)
            and np.all((labels == specialist.CLASSES.index("other")) == other),
            "unexpected owner or class",
        )
        fingerprint = hashlib.sha256(
            np.asarray([number, start, int(other), seed], dtype="<i8").tobytes()
        )
        fingerprint.update(ids.tobytes())
        fingerprint.update(coords.tobytes())
        yield number, start, other, seed, owners, windows, labels, fingerprint.hexdigest()
        begin = end


def _reference(index, other, choice):
    """Rebuild the generator's mesh and the exact chosen sensor pose without a depth frame."""
    if other:
        mesh, code = unsupported_shapes.other(index)
        seed = [62, 117_000_000 + index]
    else:
        code, mesh = readable.sample(index)
        seed = [index, int(choice)]
    rotation, shift = scan_frame.pose(mesh, seed)
    scanned = mesh @ rotation.T + shift
    span = np.ptp(scanned, axis=(0, 1))
    frame = dict(
        center_mm=5 * np.round(scan_frame._center(scanned) / 5),
        pitch_mm=5 * np.ceil((max(span) + 8) / 5) / 126,
    )
    label = scan_frame.label(code, rotation, shift)
    references = specialist.locations(
        label, frame["center_mm"], frame["pitch_mm"], training.residual_tilt(seed)
    )
    return label, scanned, frame, references


def _check_projection(windows, labels, code, references, other):
    """Require the generated classes, views and multiplicities in descriptor order.

    The synthetic crop centres already include development-matched jitter. Its
    unperturbed components are unavailable here. Only report the total offsets.
    """
    none = specialist.CLASSES.index("none")
    n = len(references)
    require(
        len(windows) == n or (not other and len(windows) == n + 1 and labels[-1] == none),
        "regenerated opening count differs",
    )
    for ref, crop, label in zip(references, windows[:n], labels[:n], strict=True):
        kind = "other" if other else code[ref.index][0]
        require(
            specialist.CLASSES[label] == kind and crop.view == ref.view,
            "regenerated opening kind or view differs",
        )
        yield np.hypot(crop.x - ref.x, crop.y - ref.y), crop.span / ref.span


def _annotation(windows, labels):
    xy = np.array([(w.x, w.y) for w in windows])
    fine = (xy + 0.5) * ZOOM - 0.5
    meta = np.column_stack((fine - np.floor(fine) - 0.5, [w.span * ZOOM for w in windows])).astype(
        "<f4"
    )
    return window_examples.annotation_digest(dict(labels=labels, meta=meta))


class Protocol(NamedTuple):
    name: str
    zoom: int
    side: int
    variant: str
    channels: int
    acquire: Callable
    annotation: Callable
    load: Callable


# V3 reuses the V2 tensor layout and unchanged nine-class trainer.
V3 = Protocol("V3", ZOOM, SIDE, "V2", 4, acquire, _annotation, specialist.load)


def _build(descriptor, settings, protocol=V3):
    _, start, other, seed, owners, windows, labels, fingerprint = descriptor
    choices = np.random.default_rng([training.SEED, start, int(other)]).integers(
        2, size=training.SHARD
    )
    boundaries = np.searchsorted(owners, np.arange(training.SHARD + 1))
    lineage = hashlib.sha256()
    offsets, images, metadata = [], [], []
    for i, (sigma, dropout, mode) in enumerate(settings):
        code, mesh, frame, references = _reference(start + i, other, choices[i])
        lineage.update(json.dumps([start + i, code, len(mesh)], allow_nan=False).encode())
        lineage.update(memoryview(np.ascontiguousarray(mesh, dtype="<f8")).cast("B"))
        segment = slice(boundaries[i], boundaries[i + 1])
        local = windows[segment]
        offsets.extend(_check_projection(local, labels[segment], code, references, other))
        if not local:
            continue
        condition = "ordinary" if mode < 0.5 else "correlated" if mode < 0.75 else "patch"
        image, meta = protocol.acquire(
            mesh, frame, local, seed=[seed, i], sigma=sigma, dropout=dropout, condition=condition
        )
        images.append(image)
        metadata.append(meta)
    pixels = np.concatenate(images).astype("<f2")
    batch = {protocol.variant: pixels, "meta": np.concatenate(metadata), "labels": labels}
    require(
        pixels.shape == (len(labels), protocol.channels, protocol.side, protocol.side)
        and np.isfinite(pixels).all(),
        "invalid fine rays",
    )
    proof = dict(
        indices=fingerprint,
        lineage=lineage.hexdigest(),
        annotations=window_examples.annotation_digest(batch),
        settings=hashlib.sha256(settings.tobytes()).hexdigest(),
    )
    require(proof["annotations"] == protocol.annotation(windows, labels), "crop drift")
    if offsets:
        radial, ratio = np.array(offsets).T
        proof["projection"] = dict(
            n=len(radial),
            max_px=float(radial.max()),
            rms_px=float(np.mean(radial**2) ** 0.5),
            scale=[float(ratio.min()), float(ratio.max())],
        )
    return batch, proof


def _worker(job, protocol=V3):
    directory, descriptor, settings = job
    number, *_, binding = descriptor
    path = directory / f"windows-{number:04d}.npz"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        proof = private_io.read_unique(receipt)
        require(
            proof["indices"] == binding
            and proof.get("protocol", "V3") == protocol.name
            and proof["sha256"] == common.digest(path)
            and proof["settings"] == hashlib.sha256(settings.tobytes()).hexdigest(),
            "changed partial release",
        )
    else:
        batch, proof = _build(descriptor, settings, protocol)
        if protocol.name != "V3":
            proof["protocol"] = protocol.name
        temp = path.with_suffix(".writing")
        with temp.open("wb") as stream:
            np.savez(stream, **batch)
        temp.replace(path)
        proof["sha256"] = common.digest(path)
        common.freeze(receipt, proof)
    return path.name, proof


def _warm():
    private_io.disable_crash_dumps()
    require(not torch.cuda.is_initialized(), "acquisition workers must be CPU-only")
    _raster(
        np.zeros((1, 3, 3)),
        1.0,
        np.zeros(1, dtype=np.int64),
        np.zeros((1, 2), dtype=np.int64),
        SIDE,
        512,
    )


def prepare(root, path, workers, protocol=V3):
    """Fork CPU geometry workers before the controller first initializes CUDA."""
    folder = root / "specialist"
    cache = folder / "windows"
    common.folder(cache)
    start = time.monotonic()
    crops = common.digest(path)
    totals, shards, proofs = Counter(), {}, []

    def jobs():
        from functools import partial

        make = partial(_worker, protocol=protocol)
        for descriptor in _descriptors(path):
            seed, labels = descriptor[3], descriptor[6]
            totals.update(specialist.CLASSES[k] for k in labels)
            yield make, (cache, descriptor, _settings(seed, "cuda"))

    _warm()
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("fork"),
        initializer=private_io.disable_crash_dumps,
    ) as pool:
        # ProcessPoolExecutor starts the entire fork pool on first submission.
        pool.submit(_warm).result()
        torch.cuda.set_per_process_memory_fraction(
            min(0.7, 5_800_000_000 / torch.cuda.get_device_properties(0).total_memory)
        )
        for name, proof in common._ordered(pool, jobs(), workers * 5):
            shards[name] = proof["sha256"]
            proofs.append(proof)
            if len(proofs) == 1 or len(proofs) % 50 == 0:
                print("fine captures", len(proofs), round(time.monotonic() - start, 1), flush=True)
    require(
        totals["other"] == training.OTHER and set(totals) == set(specialist.CLASSES),
        "incomplete training classes",
    )
    require(common.digest(path) == crops, "changed descriptors")
    summary = dict(
        protocol=protocol.name,
        zoom=protocol.zoom,
        side=protocol.side,
        layer_layout=protocol.variant,
        designs=training.COUNT,
        other=training.OTHER,
        counts=dict(totals),
        crops=crops,
        shards=shards,
        proofs=proofs,
        seconds=time.monotonic() - start,
        workers=workers,
        peak_bytes=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),
    )
    common.freeze(folder / "windows.json", summary)
    print("prepared", sum(totals.values()), round(summary["seconds"], 1), flush=True)


def verify(root, path, *, trained=True, protocol=V3):
    """Check all descriptor and annotation bindings without GPU, panels or training meshes."""
    folder = root / "specialist"
    release = folder / "windows.json"
    summary = private_io.read_unique(release)
    require(
        summary["crops"] == common.digest(path)
        and summary["protocol"] == protocol.name
        and summary["layer_layout"] == protocol.variant
        and summary["zoom"] == protocol.zoom
        and summary["side"] == protocol.side
        and summary["designs"] == training.COUNT
        and summary["other"] == training.OTHER
        and summary["peak_bytes"] < 6_000_000_000,
        "wrong acquisition",
    )
    totals, shards = Counter(), {}
    for desc, proof in zip(_descriptors(path), summary["proofs"], strict=True):
        number, _, _, _, _, windows, labels, binding = desc
        require(
            binding == proof["indices"]
            and proof.get("protocol", "V3") == protocol.name
            and protocol.annotation(windows, labels) == proof["annotations"],
            "changed example order or annotations",
        )
        for field in ("settings", "lineage", "sha256"):
            require(len(bytes.fromhex(proof[field])) == 32, "bad shard proof")
        shards[f"windows-{number:04d}.npz"] = proof["sha256"]
        totals.update(specialist.CLASSES[k] for k in labels)
    require(
        dict(totals) == summary["counts"] and shards == summary["shards"],
        "class counts or shard bindings differ",
    )
    if trained:
        weights = folder / (protocol.variant + ".pt")
        record = torch.load(weights, map_location="cpu", weights_only=True)
        report = private_io.read_unique(weights.with_suffix(".json"))
        model = protocol.load(weights)
        count = sum(p.numel() for p in model.parameters())
        n = sum(totals.values())
        require(
            model.variant == protocol.variant
            and count == report["parameters"] <= 600_000
            and report["peak_bytes"] < 6_000_000_000
            and report["weights"] == common.digest(weights)
            and record["source"] == report["source"] == common.digest(release)
            and report["examples"] == n
            and report["updates"] == training.EPOCHS * ((n + training.BATCH - 1) // training.BATCH),
            f"wrong {protocol.name} training receipt",
        )
    print(
        "verified",
        protocol.name,
        len(shards),
        "shards",
        sum(totals.values()),
        "examples",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path, help="synthetic crops.npz from window_examples.export")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--temporary", action="store_true", help="RunPod acquisition in a fresh V3 root"
    )
    mode.add_argument(
        "--verify", action="store_true", help="offline CPU verification after transfer"
    )
    parser.add_argument(
        "--v2-missed", action="store_true", help="confirm the locally verified failed V2 P1 probe"
    )
    parser.add_argument(
        "--train", action="store_true", help="run unchanged V2 layers on the new capture"
    )
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.verify:
        require(not args.train, "offline verification only")
        verify(args.root, args.path)
        return
    require(
        args.v2_missed and bool(os.environ.get("RUNPOD_POD_ID")) and args.workers > 0,
        "requires a temporary Pod and a locally verified V2 miss",
    )
    folder = args.root / "specialist"
    common.folder(folder)
    require(
        not (args.root / "selection.json").exists() and not (folder / "V2.pt").exists(),
        "need an independent V3 root",
    )
    with (folder / "training.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (folder / "windows.json").exists():
            prepare(args.root, args.path, args.workers)
        verify(args.root, args.path, trained=False)
        if args.train:
            torch.cuda.set_per_process_memory_fraction(
                min(0.7, 5_800_000_000 / torch.cuda.get_device_properties(0).total_memory)
            )
            training.train(args.root, "V2")
            verify(args.root, args.path)


if __name__ == "__main__":
    main()
