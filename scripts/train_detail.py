"""Train scan-frame decoders with fresh batched sensor draws and a shared twelve-hour ledger."""

import argparse
import fcntl
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from formacad.data import readable
from formacad.data.private_io import disable_crash_dumps, private_output
from formacad.kernel.axial_program import require
from formacad.models import aligned, checkpoint, detail, program
from scripts import train_decoders as training

LIMIT = 12 * 3600
BATCH = training.BATCH


def _first(keys, count):
    """Select exactly count entries per row, breaking equal-distance ties by sort order."""
    order = keys.argsort(-1)
    rank = torch.arange(keys.size(-1), device=keys.device)
    return torch.zeros_like(keys, dtype=torch.bool).scatter_(-1, order, rank < count)


def dropout(mask, rate, generator):
    """One local missing patch per view plus random isolated ray losses without replacement."""
    flat = mask.flatten(2)
    counts = (flat.sum(-1, keepdim=True) * rate[:, None, None]).round().long()
    patch = counts // 3
    keys = torch.rand(flat.shape, generator=generator, device=flat.device)
    center = keys.masked_fill(~flat, 2).argmin(-1, keepdim=True)
    pixels = torch.arange(flat.size(-1), device=flat.device)
    width = mask.size(-1)
    distance = (pixels // width - center // width).square() + (
        pixels % width - center % width
    ).square()
    keep = flat & ~_first(distance.masked_fill(~flat, 2 * width**2 + 1), patch)
    keys = torch.rand(flat.shape, generator=generator, device=flat.device)
    return (keep & ~_first(keys.masked_fill(~keep, 2), counts - patch)).reshape_as(mask)


def _percentile(ordered, counts, quantile):
    rank = (counts - 1) * quantile
    lo = rank.floor()
    left = ordered.gather(-1, lo.long())
    right = ordered.gather(-1, rank.ceil().long())
    return torch.lerp(left, right, rank - lo)


def measured(depth, mask, center, pitch, grid):
    """Batched camera.measure and program._input on already corrupted images."""
    n = len(depth)
    signs = depth.new_tensor([1, 1, 1, -1, -1, -1])[None, :, None, None]
    signed = depth * signs
    ordered = signed.masked_fill(~mask, torch.inf).flatten(2).sort(-1).values
    counts = mask.flatten(2).sum(-1, keepdim=True)
    q25, middle, q75, tail = [_percentile(ordered, counts, q) for q in (0.25, 0.5, 0.75, 0.95)]
    supports = torch.where(q75 - q25 > 1.5, tail, middle)
    # Median of the suffix within 1.2 mm below Q3 for each end cap.
    caps = ordered[:, 2::3]
    starts = torch.searchsorted(caps.contiguous(), (q75[:, 2::3] - 1.2).contiguous())
    rank = (starts + counts[:, 2::3] - 1) * 0.5
    supports[:, 2::3] = 0.5 * (
        caps.gather(-1, rank.floor().long()) + caps.gather(-1, rank.ceil().long())
    )
    front, back = supports.squeeze(-1).chunk(2, 1)
    spans, relative = front + back, (front - back) / 2
    bank = depth.new_full((n, program.TOKENS), torch.nan)
    bank[:, 0] = 0
    bank[:, 1:4] = spans
    bank[:, 4:7] = center + relative
    bank[:, 7] = pitch
    bank[:, 8] = depth.size(-1)
    bank[:, 9:12] = relative
    shifted = (depth - relative.repeat(1, 2)[:, :, None, None]) * signs
    pixels = (shifted / spans.repeat(1, 2)[:, :, None, None]).clamp(-2, 2)
    pixels = pixels.masked_fill(~mask, torch.nan).half()
    hints = torch.zeros((n, program.REQUEST), dtype=torch.long, device=depth.device)
    return pixels, bank, hints, detail.anchors(bank, grid)


def defects(noise, mask, generator):
    """Choose one condition per presentation, independently across the batch.

    Six independent spatial fields have the requested RMS on observed rays.
    A patch drops the nearest 5.1–14.9% of surviving pixels per view.
    """
    import torch.nn.functional as F

    device = noise.device
    mode = torch.rand(len(mask), device=device, generator=generator)
    corr = (mode >= 0.5) & (mode < 0.75)
    patch = mode >= 0.75
    x = torch.arange(-8, 9, device=device, dtype=noise.dtype)
    kernel = (-x.square() / 8).softmax(0)
    # Reflect at the edge, with independent filtering of each sensor.
    fields = noise[corr].flatten(0, 1).unsqueeze(1)
    if len(fields):
        fields = F.conv2d(F.pad(fields, (8, 8, 0, 0), mode="reflect"), kernel.view(1, 1, 1, -1))
        fields = F.conv2d(F.pad(fields, (0, 0, 8, 8), mode="reflect"), kernel.view(1, 1, -1, 1))
        fields = fields.reshape_as(noise[corr])
        valid = mask[corr]
        count = valid.sum((-1, -2), keepdim=True).clamp_min(1)
        fields = fields - (fields * valid).sum((-1, -2), keepdim=True) / count
        rms = ((fields.square() * valid).sum((-1, -2), keepdim=True) / count).sqrt()
        noise[corr] = fields / rms.clamp_min(1e-8)
    flat = mask[patch].flatten(2)
    if len(flat):
        draws = torch.rand(flat.shape, device=device, generator=generator)
        centre = draws.masked_fill(~flat, 2).argmin(-1, keepdim=True)
        rate = 0.051 + 0.098 * torch.rand(centre.shape, device=device, generator=generator)
        width = mask.size(-1)
        pixels = torch.arange(flat.size(-1), device=device)
        distance = (pixels // width - centre // width).square() + (
            pixels % width - centre % width
        ).square()
        remove = _first(
            distance.masked_fill(~flat, 2 * width**2 + 1),
            (flat.sum(-1, keepdim=True) * rate).round().long(),
        )
        mask[patch] = (flat & ~remove).reshape_as(mask[patch])
    return mode


def present(depth, mask, center, pitch, labels, grid, seed, corrupt=False):
    generator = torch.Generator(device=depth.device).manual_seed(seed)
    draws = torch.rand((2, len(depth)), generator=generator, device=depth.device)
    sigma, rate = 0.05 + 0.45 * draws[0], 0.02 + 0.13 * draws[1]
    mask = dropout(mask, rate, generator)
    noise = torch.randn(depth.shape, generator=generator, device=depth.device)
    if corrupt:
        defects(noise, mask, generator)
    noisy = depth + sigma[:, None, None, None] * noise
    return (*measured(noisy, mask, center, pitch, grid), labels)


def check_stamp(path, expected):
    stat = path.stat()
    require((stat.st_ino, stat.st_size, stat.st_mtime_ns) == expected, "changed training shard")


@cache
def source_digest(path, stamp):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def all_states(sidecar, digest, choices, codes, pitch):
    """Expand each selected observation into all actions, with no second sensor draw."""
    owners, frames, labels = [], [], []
    bank = np.full(program.TOKENS, np.nan)
    bank[8] = 128
    with np.load(sidecar, allow_pickle=False) as data:
        require(data["source"].item() == digest, "prefix bound to different views")
        for i, j in enumerate(choices):
            stock, groups, pose = readable.split(json.loads(codes[i]))
            actions = json.loads(data[f"actions_{i}_{j}"].item())
            images = data[f"depth_{i}_{j}"]
            require(
                actions[:-1] == [[], *groups, []] and len(images) == len(actions),
                "incomplete supervision",
            )
            require(
                np.isnan(images[0]).all() and np.isfinite(images[1:]).any((1, 2, 3)).all(),
                "invalid feedback",
            )
            owners.extend([i] * len(images))
            frames.append(images)
            bank[7] = pitch[i]
            labels.extend(program._targets(stock + action + pose, bank) for action in actions)
    return np.asarray(owners), np.concatenate(frames), np.stack(labels)


def expand(inputs, owners, frames, labels):
    """Normalize upright feedback in the noisy bank used for all states of that design."""
    pixels, bank, hints, anchors, _ = inputs
    values = bank[owners]
    shift = values[:, 9:12].repeat(1, 2)[:, :, None, None]
    span = values[:, 1:4].repeat(1, 2)[:, :, None, None]
    signs = frames.new_tensor([1, 1, 1, -1, -1, -1])[None, :, None, None]
    feedback = ((frames - shift) * signs / span).clamp(-2, 2).half()
    return torch.cat([pixels[owners], feedback], 1), values, hints[owners], anchors[owners], labels


class Batches(torch.utils.data.Dataset):
    """Choose one of two paired poses per design. Never use a clean depth for measurement."""

    def __init__(
        self,
        source,
        stamps,
        count,
        seed,
        total,
        skip,
        attempt,
        timing,
        prefix=None,
        cache_dir=None,
        earlier_presentations=0,
    ):
        require(not (prefix and cache_dir), "feedback sidecars require raw input")
        self.cache_dir = cache_dir
        self.prefix = prefix
        self.source = source
        self.stamps = stamps
        self.order = training.schedule(count, seed, earlier_presentations + total)[
            earlier_presentations // BATCH + skip :
        ]
        self.skip = skip
        self.entropy = [5808, seed, attempt, int(timing)]
        if earlier_presentations:
            self.entropy.append(earlier_presentations)

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        start = int(self.order[i])
        path = self.source / f"shard-{start:06d}.npz"
        rng = np.random.default_rng([*self.entropy, self.skip + i])
        indices = np.arange(BATCH), rng.integers(2, size=BATCH)

        if self.cache_dir:
            from scripts import cache_training

            data = cache_training.load(
                self.source, self.cache_dir, start, self.stamps[start], indices[1]
            )
            depth = np.concatenate([data[p + "depth_mm"] for p in ("", "negative_")], 1)
            mask = np.concatenate([data[p + "mask"] for p in ("", "negative_")], 1)
            center, pitch, codes = data["center_mm"], data["pitch_mm"], data["program"]
        else:
            check_stamp(path, self.stamps[start])
            with np.load(path, allow_pickle=False) as data:

                def views(key):
                    return np.concatenate([data[p + key][indices] for p in ("", "negative_")], 1)

                depth, mask = views("depth_mm"), views("mask")
                center, pitch = data["center_mm"][indices], data["pitch_mm"][indices]
                codes = data["program"][indices]
            check_stamp(path, self.stamps[start])
        # With no supplied measurements the only metadata needed for label
        # encoding is pixel scale. All numerical inputs are measured after noise.
        labels = []
        bank = np.full(program.TOKENS, np.nan)
        bank[8] = 128
        for code, scale in zip(codes, pitch, strict=True):
            bank[7] = scale
            labels.append(program._targets(json.loads(code), bank))
        extra = ()
        if self.prefix:
            directory, stamps = self.prefix
            sidecar = directory / path.name
            check_stamp(sidecar, stamps[start])
            extra = all_states(
                sidecar, source_digest(path, self.stamps[start]), indices[1], codes, pitch
            )
            check_stamp(sidecar, stamps[start])
            check_stamp(path, self.stamps[start])
        return (
            (depth, mask, center.astype("f4"), pitch.astype("f4"), np.stack(labels)),
            int(rng.integers(2**63 - 1)),
            extra,
        )


def cosine_rate(step, steps, peak=0.00035):
    """Warm up, then decay continuously to exactly zero on the last update."""
    require(1 <= step <= steps and steps >= 2, "invalid schedule")
    warm = min(150, max(1, steps // 10))
    if step <= warm:
        return peak * step / warm
    return peak * (1 + math.cos(math.pi * (step - warm) / (steps - warm))) / 2


def track_tail(record, step, steps, loss):
    """Compare the two halves of the final tenth, prorating boundary updates."""
    if step * 20 <= 18 * steps:
        return
    tail = record.setdefault(
        "tail_loss",
        dict(sums=[0.0, 0.0], weights=[0.0, 0.0], means=[None, None], decline_fraction=None),
    )
    for i in range(2):
        overlap = min(step * 20, (19 + i) * steps) - max((step - 1) * 20, (18 + i) * steps)
        if overlap > 0:
            tail["weights"][i] += overlap / 20
            tail["sums"][i] += loss * overlap / 20
            tail["means"][i] = tail["sums"][i] / tail["weights"][i]
    if step == steps:
        before, after = tail["means"]
        if before:
            tail["decline_fraction"] = (before - after) / before


def train(args):
    os.umask(0o077)
    disable_crash_dumps()
    torch.set_num_threads(1)
    require(args.count in (96000, 192000) or (args.timing and args.count == 2560), "invalid size")
    require(
        args.seed >= 0 and args.workers >= 0 and BATCH % args.microbatch == 0, "invalid options"
    )
    if args.arm == aligned.FINE_ARM or getattr(args, "continuation", None):
        require(
            args.gen59 and args.defects and args.arm in ("P2", aligned.FINE_ARM),
            "finer-grid and continuation runs require the defect-trained P2 schedule",
        )
        require(
            args.timing or (args.count == 192000 and args.presentations == 2400000),
            "wrong Gen-61 training schedule",
        )
    elif args.gen59:
        require(args.arm in detail.GEN59_ARMS, "invalid Gen-59 arm")
    else:
        require(args.arm in detail.ARMS and args.presentations <= 2400000, "expected --gen59")
    output = args.output.resolve()
    if not output.exists():
        private_output(output)
    require(
        not any((p / ".git").exists() for p in (output, *output.parents)), "private output required"
    )
    with (output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(args, output)


def _run(args, output):
    total = training.TIMING_STEPS * BATCH if args.timing else args.presentations
    name = ("timing-" if args.timing else "") + f"{args.arm}-{args.count}-{total}-{args.seed}"
    if args.defects:
        name = "defect-" + name
    continuation = getattr(args, "continuation", None)
    if continuation:
        name = "continued-" + name
    final, state = output / (name + ".pt"), output / ("state-" + name + ".pt")
    report = final.with_suffix(".json")
    require(not final.exists() and not report.exists(), "result exists")
    budget = training.Ledger(output / "gpu-seconds", LIMIT)
    cooler = training.Cooling()
    if args.cache:
        from scripts import cache_training

        digest, stamps = cache_training.binding(
            args.source, args.cache, args.count, args.derive_binding
        )
    else:
        digest, stamps = training.binding(args.source, args.count, derive=args.derive_binding)
    plan = dict(
        version=detail.VERSION,
        arm=args.arm,
        programs=args.count,
        examples=total,
        seed=args.seed,
        batch_size=BATCH,
        microbatch=args.microbatch,
        sha256=digest,
    )
    if args.defects:
        plan["defects"] = True
    require(bool(args.prefix) == (args.arm == "B"), "only B requires --prefix")
    if args.gen59:
        plan["schedule"] = "warmup-cosine-zero"
    parent = None
    if continuation:
        # Bind the actual opened file to this schedule, including after a retry.
        with continuation.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            before = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            parent = torch.load(stream, map_location="cpu", weights_only=True)
            after = os.fstat(stream.fileno())
            require(
                (stat.st_size, stat.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                "changed continuation checkpoint",
            )
        summary = parent["summary"]
        require(
            parent["version"] == detail.VERSION
            and parent["operations"] == list(program.OPS)
            and summary["arm"] == parent["arm"] == args.arm
            and summary["seed"] == args.seed
            and summary["programs"] == 192000
            and summary["defects"]
            and summary["examples"] == summary["steps"] * BATCH == 2400000
            and summary["schedule"] == "warmup-cosine-zero"
            and not summary["timing"]
            and not summary.get("parent_sha256")
            and (args.timing or digest == summary["sha256"]),
            "wrong continuation checkpoint",
        )
        plan.update(parent_sha256=before, earlier_presentations=2400000, peak_lr=0.000175)
    prefix = None
    if args.prefix:
        require(args.timing or (args.count == 96000 and total == 600000), "optional arm budget")
        plan["prefix_sha256"], stamps_b = training.binding(
            args.prefix, args.count, derive=args.derive_binding
        )
        prefix = args.prefix, stamps_b
    previous = None
    record = dict(
        steps=0,
        supervised_states=0,
        seconds=0.0,
        cooling=0.0,
        cpu_rest=0.0,
        peak_celsius=0,
        peak_reserved_bytes=0,
        history=[],
    )
    if state.exists():
        require(not args.timing, "unexpected pilot checkpoint")
        previous = torch.load(state, map_location="cpu", weights_only=True)
        require(previous["plan"] == plan, "changed training plan")
        record = previous["record"]
        require(
            0 < record["steps"] == record["history"][-1]["step"] <= total // BATCH, "invalid resume"
        )
    counter = output / ("attempt-" + name)
    attempt = int(counter.read_text()) + 1 if counter.exists() else 0
    training._write(counter, str(attempt))
    dataset = Batches(
        args.source,
        stamps,
        args.count,
        args.seed,
        total,
        record["steps"],
        attempt,
        args.timing,
        prefix,
        args.cache,
        plan.get("earlier_presentations", 0),
    )
    loader = iter(
        torch.utils.data.DataLoader(
            dataset,
            batch_size=None,
            num_workers=args.workers,
            worker_init_fn=training._worker,
            multiprocessing_context="spawn" if args.workers else None,
            pin_memory=True,
            prefetch_factor=1 if args.workers else None,
        )
    )
    start, carried, cooled, wall = (
        budget.used,
        record["seconds"],
        record["cooling"],
        time.monotonic(),
    )
    record["cpu_rest"] += training.rest_cpu()
    cooler.wait()
    with budget.charge():
        capacity = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(training.allocation_fraction(capacity))
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(args.seed)
        if parent is None:
            model = detail.create(args.arm)
        else:
            model, _ = checkpoint.restore_record(
                parent,
                lambda: detail.create(args.arm),
                version=detail.VERSION,
                arm=args.arm,
                operations=list(program.OPS),
            )
        model = model.cuda().train()
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        require(5_000_000 <= parameters <= 8_000_000, "parameter budget")
        optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01, fused=True)
        if previous is not None:
            model.load_state_dict(previous["weights"], strict=True)
            optimizer.load_state_dict(previous["optimizer"])
    running = []
    for batch, seed, extra in loader:
        record["cpu_rest"] += training.rest_cpu()
        cooler.wait()
        step = record["steps"] + 1
        with budget.charge():
            decay = max(0.0, ((step - 1) * BATCH / total - 0.65) / 0.35)
            optimizer.param_groups[0]["lr"] = (
                0.00035 * min(1.0, step / 150) * (0.08 + 0.92 * (1 + math.cos(math.pi * decay)) / 2)
            )
            if args.gen59:
                optimizer.param_groups[0]["lr"] = cosine_rate(
                    step, total // BATCH, plan.get("peak_lr", 0.00035)
                )
                # Reproduce crop jitter, teacher selection and DN noise after a resume.
                torch.cuda.manual_seed(seed)
            optimizer.zero_grad(set_to_none=True)
            inputs = present(
                *(x.cuda(non_blocking=True) for x in batch), model.side, seed, corrupt=args.defects
            )
            if extra:
                inputs = expand(inputs, *(x.cuda(non_blocking=True) for x in extra))
            states = len(inputs[0])
            losses = []
            for begin in range(0, states, args.microbatch):
                part = [x[begin : begin + args.microbatch] for x in inputs]
                loss = program.loss(model, *part) * (len(part[0]) / states)
                loss.backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            running.append(float(torch.stack(losses).sum()))
        if args.gen59:
            track_tail(record, step, total // BATCH, running[-1])
        record["steps"] = step
        record["supervised_states"] += states
        if (
            step == 1
            or step % training.PERIOD == 0
            or step * BATCH == total
            or (args.timing and step % 10 == 0)
        ):
            if not args.timing:
                with budget.charge():
                    weights = training._host(model.state_dict())
                    optim = training._host(optimizer.state_dict())
            record.update(
                seconds=carried + budget.used - start,
                cooling=cooled + cooler.seconds,
                peak_celsius=max(record["peak_celsius"], cooler.peak),
                peak_reserved_bytes=max(
                    record["peak_reserved_bytes"], torch.cuda.max_memory_reserved()
                ),
            )
            require(record["peak_reserved_bytes"] < 6_000_000_000, "GPU memory budget")
            event = dict(
                step=step,
                attempt=attempt,
                loss=sum(running) / len(running),
                active_seconds=record["seconds"],
                ledger=budget.used,
                cooling_seconds=record["cooling"],
                cpu_rest_seconds=record["cpu_rest"],
                session_wall_seconds=time.monotonic() - wall,
                peak_celsius=record["peak_celsius"],
                peak_reserved_bytes=record["peak_reserved_bytes"],
            )
            if args.gen59:
                event.update(lr=optimizer.param_groups[0]["lr"], block_steps=len(running))
            require(math.isfinite(event["loss"]), "nonfinite training loss")
            record["history"].append(event)
            if not args.timing:
                training._save(
                    state, dict(plan=plan, record=record, weights=weights, optimizer=optim)
                )
            budget.settle()
            print(json.dumps(event), flush=True)
            running.clear()
    require(record["steps"] * BATCH == total, "incomplete training")
    if not args.timing:
        with budget.charge():
            weights = training._host(model.state_dict())
        budget.settle()
    summary = dict(
        plan,
        **record,
        parameters=parameters,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        ledger=budget.used,
        timing=args.timing,
    )
    if not args.timing:
        staging = output / ("check-" + name + ".pt")
        training._save(
            staging,
            dict(
                version=detail.VERSION,
                arm=args.arm,
                operations=list(program.OPS),
                weights=weights,
                summary=summary,
            ),
        )
        detail.load(staging)
        staging.replace(final)
    training._write(report, json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "output", type=Path, help="shared private directory containing the single ledger"
    )
    parser.add_argument(
        "--arm",
        choices=tuple(dict.fromkeys((*detail.ARMS, *detail.GEN59_ARMS, aligned.FINE_ARM))),
        required=True,
    )
    parser.add_argument(
        "--gen59",
        action="store_true",
        help="aligned decoder study with a full cosine schedule (including AR fallback)",
    )
    parser.add_argument(
        "--prefix", type=Path, help="all-state sidecars from scan_prefixes.py for optional B only"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=96000)
    parser.add_argument(
        "--presentations", type=int, choices=(600000, 2400000, 4800000), default=600000
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="verified optional cache_training.py directory, retaining raw shards",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--microbatch", type=int, choices=(8, 16, 32, 64), default=64)
    parser.add_argument(
        "--timing", action="store_true", help="40 disposable steps, no saved weights"
    )
    parser.add_argument(
        "--derive-binding", action="store_true", help="derive digest from ordered shard bytes"
    )
    parser.add_argument("--defects", action="store_true", help="Gen-60 mixed capture training")
    parser.add_argument(
        "--continue-from",
        dest="continuation",
        type=Path,
        help="restart a fully trained P2 or T1 checkpoint at half peak rate",
    )
    train(parser.parse_args())
