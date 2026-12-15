"""Private Gen-62 joint-jitter sampling, controlled V1/V2 training and paired probe."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from formacad.data import private_io, readable
from formacad.eval import scan_frame
from formacad.kernel.axial_program import require
from formacad.models import opening_specialist as specialist
from scripts import aperture_predict, cache_training, check_readability as common
from scripts import detail_panel, specialist_panel, train_decoders, train_detail

SEED = 6200
COUNT = 192_000
OTHER = 20_032
SHARD = readable.SHARD
LABELS = (*aperture_predict.BASE, aperture_predict.T1)
EPOCHS = 10
BATCH = 384


def residual_tilt(seed):
    """The rotation draw is independent of the mesh. Only the pivot shift uses its bounds."""
    matrix, _ = scan_frame.pose(np.zeros((1, 3, 3)), seed)
    rotation = Rotation.from_matrix(matrix)
    _, _, z, w = rotation.as_quat()
    twist = Rotation.from_rotvec([0.0, 0.0, -2 * np.arctan2(z, w)])
    return (rotation * twist).as_euler("xyz", degrees=True)


def development(root, stage):
    sealed = common.read_unique(root / "dev.json")
    require(set(sealed) == {detail_panel.key("dev", i) for i in range(1000)}, "short panel")
    for i, key in enumerate(sorted(sealed)):
        common.cool()
        meta, obs, _ = detail_panel.read(root, key, sealed[key])
        require(meta["panel"] == "dev", "development only")
        for label in LABELS:
            row = common.read_unique(root / stage / label / (key + ".json"))
            require(row["sha"] == sealed[key], "changed development capture")
            yield i, label, meta["truth"], obs, row["base"]


def measure(root):
    started = time.monotonic()
    samples = []
    failed = 0
    for i, label, truth, obs, draft in development(root, "numeric"):
        failed += int(not draft["code"])
        samples.extend(
            specialist.jitter(
                truth,
                draft["code"],
                obs,
                draft["tilt"],
                reference_tilt=residual_tilt([62, specialist_panel.START["dev"] + i]),
            )
        )
    values = np.asarray(samples)
    require(np.isfinite(values).all() and (values[:, 2] > 0).all(), "invalid residual")
    percentiles = [5, 25, 50, 75, 95, 99]

    def quantiles(x):
        return np.percentile(x, percentiles).tolist()

    summary = dict(
        attempts=4000,
        failed=failed,
        n=len(samples),
        percentiles=percentiles,
        dx_px=quantiles(values[:, 0]),
        dy_px=quantiles(values[:, 1]),
        radial_px=quantiles(np.linalg.norm(values[:, :2], axis=1)),
        span_ratio=quantiles(values[:, 2]),
        seconds=time.monotonic() - started,
    )
    common.freeze(
        root / "specialist/jitter.json", dict(summary, samples=np.asarray(samples).tolist())
    )
    print(summary, flush=True)


def negative(windows, mask, rng, rim):
    """Draw from clean stock hits, avoiding projected openings on either side."""
    for _ in range(5):
        view = int(rng.integers(6))
        valid = mask[view]
        y = int(rng.choice(np.flatnonzero(valid.any(axis=1))))
        row = np.flatnonzero(valid[y])
        x = int(rng.choice(row[[0, -1]] if rim else row))
        if not rim and (x - row[0] < 4 or row[-1] - x < 4):
            continue
        x, y = np.array([x, y]) + rng.uniform(-0.5, 0.5, 2)
        span = float(rng.uniform(4, 20))
        if all(
            (x - w.x) ** 2 + (y - w.y) ** 2 > ((span + w.span) / 2 + 1) ** 2
            for w in windows
            if view % 3 == w.view % 3
        ):
            return specialist.Window(-1, view, float(x), float(y), span)
    return None


def examples(data, start, choices, residuals, rng, other):
    """Jitter each reference instance with an intact joint empirical residual."""
    labels, owners, windows = [], [], []
    masks = np.concatenate([data["mask"], data["negative_mask"]], axis=1)
    for i, text in enumerate(data["program"]):
        code = json.loads(text)
        seed = [62, 117_000_000 + start + i] if other else [start + i, int(choices[i])]
        projected = specialist.locations(
            code, data["center_mm"][i], data["pitch_mm"][i], residual_tilt(seed)
        )
        for window in projected:
            dx, dy, ratio = residuals[rng.integers(len(residuals))]
            windows.append(
                window._replace(x=window.x + dx, y=window.y + dy, span=window.span * ratio)
            )
            labels.append("other" if other else code[window.index][0])
            owners.append(i)
        if not other and rng.random() < 0.35:
            empty = negative(projected, masks[i], rng, rim=bool(rng.integers(2)))
            if empty:
                windows.append(empty)
                labels.append("none")
                owners.append(i)
    return np.asarray(owners), windows, np.array([specialist.CLASSES.index(k) for k in labels])


def sensor(depth, mask, seed):
    """Identical draws to train_detail.present(corrupt=True), retaining float32 native depth."""
    generator = torch.Generator(device=depth.device).manual_seed(seed)
    draws = torch.rand((2, len(depth)), generator=generator, device=depth.device)
    sigma, rate = 0.05 + 0.45 * draws[0], 0.02 + 0.13 * draws[1]
    mask = train_detail.dropout(mask, rate, generator)
    noise = torch.randn(depth.shape, generator=generator, device=depth.device)
    train_detail.defects(noise, mask, generator)
    return depth + sigma[:, None, None, None] * noise, mask


@torch.inference_mode()
def paired(data, examples, seed, device):
    owners, windows, labels = examples

    def tensor(values, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(values), dtype=dtype, device=device)

    depths = np.concatenate([data["depth_mm"], data["negative_depth_mm"]], axis=1)
    masks = np.concatenate([data["mask"], data["negative_mask"]], axis=1)
    depth, mask = sensor(tensor(depths), tensor(masks, torch.bool), seed)
    center, pitch = tensor(data["center_mm"]), tensor(data["pitch_mm"])
    pixels, bank, *_ = train_detail.measured(depth, mask, center, pitch, 8)
    args = (
        tensor(owners, torch.long),
        tensor([w.view for w in windows], torch.long),
        tensor([(w.x, w.y) for w in windows]),
        tensor([w.span for w in windows]),
    )
    control = specialist.control(pixels, bank, *args)
    native, meta = specialist.native(depth, mask, *args, pitch)
    return dict(
        V1=control.half().cpu().numpy(),
        V2=native.half().cpu().numpy(),
        meta=meta.cpu().numpy(),
        labels=labels,
    )


def read_shard(root, start, other, digest, choices):
    if other:
        path = root / "specialist/other" / f"shard-{start:06d}.npz"
        require(common.digest(path) == digest, "changed other example")
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k][:, 0] for k in data.files}
    # Portable cache shards retain creation-host inode and timestamp values.
    # Authenticate the compressed bytes in decode and the embedded release
    # hash against the local manifest, as in cache_training.binding(derive=True).
    _, cached = cache_training.paths(root / "train", root / "cache", start)
    blob = cached.read_bytes()
    header = cache_training.HEADER.unpack_from(blob, 32)
    require(header[1].hex() == digest, "wrong release")
    return cache_training.decode(blob, choices, header[2:5])


def make_windows(root, start, other, digest, residuals, device="cuda"):
    rng = np.random.default_rng([SEED, start, int(other)])
    choices = rng.integers(2, size=SHARD)
    data = read_shard(root, start, other, digest, choices)
    rows = examples(data, start, choices, residuals, rng, other)
    batch = paired(data, rows, int(rng.integers(2**63 - 1)), device)
    require(all(np.isfinite(a).all() for a in batch.values()), "invalid training window")
    return batch


def prepare(root):
    folder = root / "specialist"
    source = common.read_unique(root / "train/manifest-192000.json")
    require([r["start"] for r in source] == list(range(0, COUNT, SHARD)), "wrong training set")
    other = common.read_unique(folder / "other/manifest.json")
    require(set(other) == {f"shard-{i:06d}.npz" for i in range(0, OTHER, SHARD)}, "wrong B3 set")
    jitter = folder / "jitter.json"
    residuals = np.asarray(common.read_unique(jitter)["samples"])
    cache = folder / "windows"
    common.folder(cache)
    plan = [(False, r["start"], r["sha256"]) for r in source]
    plan.extend((True, i, other[f"shard-{i:06d}.npz"]) for i in range(0, OTHER, SHARD))
    binding = detail_panel.binding([plan, common.digest(jitter), SEED])
    common.freeze(cache / "inputs.json", dict(binding=binding))
    cooling = train_decoders.Cooling()
    started = time.monotonic()
    elapsed = 0
    totals = Counter()
    shards = {}
    for number, (is_other, start, digest) in enumerate(plan):
        path = cache / f"windows-{number:04d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                labels = saved["labels"]
        else:
            before = time.monotonic()
            common.cool()
            cooling.wait()
            elapsed += time.monotonic() - before
            batch = make_windows(root, start, is_other, digest, residuals)
            labels = batch["labels"]
            temp = path.with_suffix(".writing")
            with temp.open("wb") as stream:
                np.savez(stream, **batch)
                stream.flush()
                os.fsync(stream.fileno())
            temp.replace(path)
        totals.update(specialist.CLASSES[k] for k in labels)
        shards[path.name] = common.digest(path)
        if number % 50 == 0:
            print(
                "paired",
                number + 1,
                sum(totals.values()),
                round(time.monotonic() - started, 2),
                "cooling",
                round(elapsed, 2),
                flush=True,
            )
    require(totals["other"] == OTHER and set(totals) == set(specialist.CLASSES), "missing class")
    summary = dict(
        designs=COUNT,
        other=OTHER,
        counts=dict(totals),
        binding=binding,
        peak_bytes=torch.cuda.max_memory_reserved(),
        seconds=time.monotonic() - started,
        cooling_seconds=elapsed,
        peak_gpu_c=cooling.peak,
    )
    common.freeze(folder / "windows.json", dict(summary, shards=shards))
    print(summary, flush=True)


def arrays(folder, variant, shape=None):
    """Load a single variant into host RAM. Every shuffled epoch sees the same examples."""
    source = common.read_unique(folder / "windows.json")
    n = sum(source["counts"].values())
    if shape is None:
        shape = (3, 24, 24) if variant == "V1" else (4, 32, 32)
    images = np.empty((n, *shape), dtype=np.float16)
    labels = np.empty(n, dtype=np.int64)
    meta = np.empty((n, 3), dtype=np.float32)
    begin = 0
    for name, digest in sorted(source["shards"].items()):
        path = folder / "windows" / name
        require(common.digest(path) == digest, "changed examples")
        with np.load(path, allow_pickle=False) as data:
            end = begin + len(data["labels"])
            labels[begin:end] = data["labels"]
            meta[begin:end] = data["meta"]
            images[begin:end] = data[variant]
            begin = end
    require(begin == n, "incomplete window release")
    return images, labels, meta


def example_digest(variant, images, labels, meta):
    """Hash the ordered training arrays independent of NPZ compression and host metadata."""
    hasher = hashlib.sha256(variant.encode("ascii"))
    for array in (images, labels, meta):
        value = np.ascontiguousarray(array)
        hasher.update(json.dumps([value.dtype.str, value.shape]).encode("ascii"))
        hasher.update(memoryview(value).cast("B"))
    return hasher.hexdigest()


def verify_release(folder, variant, report):
    """Authenticate local or independently regenerated paired examples."""
    paired = common.digest(folder / "windows.json")
    proof = folder / "equivalence.json"
    if proof.exists():
        verified = common.read_unique(proof)
        require(
            verified["source"] == report["source"] == common.digest(folder / "regenerated.json")
            and verified["release"] == paired
            and verified["examples"] == report["examples"],
            "different paired release",
        )
    elif report["source"] != paired:
        require(
            report.get("examples_sha256") == example_digest(variant, *arrays(folder, variant)),
            "changed paired examples",
        )


def train(root, variant, *, shape=None, factory=specialist.Specialist, restore=specialist.load):
    if variant in ("V4", "V5"):
        require(bool(os.environ.get("RUNPOD_POD_ID")), "rescan training requires a temporary Pod")
    started = time.monotonic()
    folder = root / "specialist"
    stem = folder / variant
    require(not stem.with_suffix(".pt").exists(), "already trained")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    images, labels, meta = arrays(folder, variant, shape)
    model = factory(variant).cuda().train()
    parameters = sum(p.numel() for p in model.parameters())
    require(parameters <= 600_000, "oversize specialist")
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01)
    cooling = train_decoders.Cooling()
    cooldown = 0
    updates = 0
    steps = EPOCHS * ((len(labels) + BATCH - 1) // BATCH)
    training_seconds = time.monotonic()
    history = []
    for epoch in range(EPOCHS):
        order = rng.permutation(len(labels))
        loss_sum = torch.zeros((), device="cuda")
        correct = torch.zeros((), device="cuda")
        for start in range(0, len(labels), BATCH):
            if updates % 10 == 0:
                torch.cuda.synchronize()
                before = time.monotonic()
                common.cool()
                cooling.wait()
                cooldown += time.monotonic() - before
            selected = order[start : start + BATCH]
            x = torch.from_numpy(images[selected]).cuda()
            y = torch.from_numpy(labels[selected]).cuda()
            info = torch.from_numpy(meta[selected]).cuda() if variant != "V1" else None
            updates += 1
            optimizer.param_groups[0]["lr"] = train_detail.cosine_rate(updates, steps, 0.002)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, info)
            loss = model.loss(logits, y, info) if variant == "V5" else F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(selected)
            correct += (logits.detach().argmax(1) == y).sum()
        epoch_loss = (loss_sum / len(labels)).item()
        accuracy = (correct / len(labels)).item()
        require(np.isfinite(epoch_loss), "non-finite loss")
        history.append(
            dict(
                epoch=epoch + 1,
                loss=epoch_loss,
                accuracy=accuracy,
                seconds=time.monotonic() - started,
                cooling_seconds=cooldown,
            )
        )
        print(variant, history[-1], flush=True)
    peak = torch.cuda.max_memory_reserved()
    require(peak < 6_000_000_000 and updates == steps, "memory or schedule violation")
    record = dict(
        schema=specialist.SCHEMA,
        variant=variant,
        classes=specialist.CLASSES,
        weights=model.cpu().state_dict(),
        source=common.digest(folder / "windows.json"),
    )
    if variant == "V5":
        record["objective"] = model.objective
    train_decoders._save(stem.with_suffix(".pt"), record)
    restored = restore(stem.with_suffix(".pt"))
    require(
        all(torch.equal(t, restored.state_dict()[k]) for k, t in record["weights"].items()),
        "weight mismatch",
    )
    # V5 uses the same half-pitch images as V4. Keep the V4 hash prefix so
    # the complete ordered arrays can be compared after discarding the worker.
    digest_variant = "V4" if variant == "V5" else variant
    summary = dict(
        parameters=parameters,
        examples=len(labels),
        examples_sha256=example_digest(digest_variant, images, labels, meta),
        updates=updates,
        peak_bytes=peak,
        cooling_seconds=cooldown,
        peak_gpu_c=cooling.peak,
        epochs=history,
        source=record["source"],
        weights=common.digest(stem.with_suffix(".pt")),
        train_seconds=time.monotonic() - training_seconds,
        seconds=time.monotonic() - started,
    )
    if variant == "V5":
        summary.update(objective=record["objective"], digest_variant=digest_variant)
    common.freeze(stem.with_suffix(".json"), summary)


def choose(results):
    for name in specialist.VARIANTS:
        if results[name]["passed"]:
            return name

    def score(name):
        bins = results[name]["bins"]
        return tuple(
            bins[key]["specialist"] / max(1, bins[key]["n"]) for key in ("all/4-8", "step/4-8")
        )

    return max(specialist.VARIANTS, key=score)


def probe(root):
    started = time.monotonic()
    folder = root / "specialist"
    models = {}
    records = {name: [] for name in specialist.VARIANTS}
    for name in specialist.VARIANTS:
        path = folder / f"{name}.pt"
        data = common.read_unique(folder / f"{name}.json")
        require(data["weights"] == common.digest(path), "wrong specialist")
        verify_release(folder, name, data)
        record = torch.load(path, map_location="cpu", weights_only=True)
        require(record["source"] == data["source"] and record["variant"] == name, "wrong input")
        models[name] = specialist.load(path)
    for i, label, truth, obs, draft in development(root, "fitted"):
        for name, model in models.items():
            code = draft["code"]
            scores = specialist.predict(model, obs, code, draft["tilt"])
            records[name].extend(specialist.probe(truth, code, scores, float(obs["pitch_mm"])))
    results = {name: specialist.summarize(rows) for name, rows in records.items()}
    for name, report in results.items():
        print(name, report["bins"]["all/4-8"], report["bins"]["step/4-8"], flush=True)
    selected = choose(results)
    common.freeze(
        folder / "probe.json",
        dict(
            results,
            selected=selected,
            attempts=4000,
            seconds=time.monotonic() - started,
            weights=common.digest(folder / f"{selected}.pt"),
        ),
    )
    print("selected", selected, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("jitter", "prepare", *specialist.VARIANTS, "probe"))
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    root = args.root
    require(not (root / "selection.json").exists(), "development closed")
    folder = root / "specialist"
    common.folder(folder)
    with (folder / "training.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage in ("prepare", *specialist.VARIANTS):
            torch.cuda.set_per_process_memory_fraction(0.7)
        if args.stage == "jitter":
            measure(root)
        elif args.stage == "prepare":
            prepare(root)
        elif args.stage == "probe":
            probe(root)
        else:
            train(root, args.stage)


if __name__ == "__main__":
    main()
