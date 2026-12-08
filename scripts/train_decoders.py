"""Train a single from-scratch decoder arm locally, sharing one GPU ledger across runs.

A presentation is one freshly observed example and one optimizer minibatch contains
one shuffled shard of independent designs. For B it supervises a single trajectory
step. Repeated passes in C use the same presentation. Validation never enters here.
"""

import argparse
from contextlib import contextmanager
import fcntl
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from formacad.data import readable
from formacad.data.private_io import disable_crash_dumps, private_output
from formacad.kernel.axial_program import require
from formacad.models import program

TOTAL = 600_000
BATCH = readable.SHARD
LIMIT = 14 * 3600
SIZES = (24_000, 48_000, 96_000, 192_000)
PERIOD = 125
TIMING_STEPS = 40


def _write(path, text):
    temp = path.with_suffix(".writing")
    with temp.open("w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _save(path, record):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        torch.save(record, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


class Ledger:
    """Prepay synchronized GPU work. A crash forfeits the outstanding reservation.

    The caller holds the exclusive run lock. Charge transfers, optimizer work,
    matching, synchronization and checkpoint copies. Idle loader waits, saving
    CPU snapshots to disk and thermal rests have no outstanding GPU kernels.
    """

    def __init__(self, path, limit=LIMIT):
        self.path = path
        self.limit = limit
        self.used = float(path.read_text()) if path.exists() else 0.0
        require(0 <= self.used < limit, "GPU allowance exhausted")
        self.reserved = self.used

    @contextmanager
    def charge(self, sync=torch.cuda.synchronize):
        if self.reserved - self.used < 10:
            require(self.limit - self.used >= 10, "GPU allowance exhausted")
            self.reserved = min(self.limit, self.used + 60)
            _write(self.path, str(self.reserved))
        start = time.monotonic()
        try:
            yield
        finally:
            sync()
            self.used += time.monotonic() - start
            if self.used > self.reserved:
                self.reserved = self.used
                _write(self.path, str(self.used))
            require(self.used < self.limit, "GPU allowance exhausted")

    def settle(self):
        _write(self.path, str(self.used))
        self.reserved = self.used


@cache
def _sensor():
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (zone / "type").read_text().strip() == "x86_pkg_temp":
                return zone / "temp"
        except OSError:
            continue
    return None


def rest_cpu():
    """Let this process idle at a batch boundary. Never touch host power settings."""
    sensor = _sensor()
    if sensor is None or int(sensor.read_text()) < 92000:
        return 0.0
    start = time.monotonic()
    while int(sensor.read_text()) > 87000:
        require(time.monotonic() - start < 300, "CPU did not cool")
        time.sleep(0.5)
    return time.monotonic() - start


class Cooling:
    """Poll without modifying the desktop GPU's fan curve or power policy."""

    def __init__(self):
        self.next = 0.0
        self.seconds = 0.0
        self.peak = 0

    def wait(self):
        if time.monotonic() < self.next:
            return
        start = time.monotonic()
        resting = False
        while True:
            temp = int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        "0",
                        "--query-gpu=temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=10,
                ).strip()
            )
            self.peak = max(self.peak, temp)
            if temp < (85 if resting else 90):
                break
            require(time.monotonic() - start < 300, "GPU did not cool")
            resting = True
            time.sleep(6)
        self.next = time.monotonic() + 5
        if resting:
            self.seconds += time.monotonic() - start


def schedule(count, seed, total=TOTAL):
    """Shuffle shards without replacement each pass, truncate only the final pass."""
    require(count % BATCH == total % BATCH == 0 and count > 0, "invalid presentation budget")
    rng = np.random.default_rng([5751, seed])
    order = np.arange(0, count, BATCH)
    return np.concatenate([rng.permutation(order) for _ in range(math.ceil(total / count))])[
        : total // BATCH
    ]


def binding(directory, count, *, derive=False):
    """Hash contiguous shards in order and detect replacement during training.

    A temporary compute host can derive the same aggregate directly from
    synthetic shard bytes. The local evaluator still authenticates that digest
    against the independently sealed local release before scoring.
    """
    starts = list(range(0, count, BATCH))
    if derive:
        entries = [dict(start=start) for start in starts]
    else:
        entries = json.loads((directory / f"manifest-{count}.json").read_text())
        require([row["start"] for row in entries] == starts, "incomplete release")
    hashes = hashlib.sha256()
    stamps = {}
    for row in entries:
        rest_cpu()
        start = row["start"]
        path = directory / f"shard-{start:06d}.npz"
        stamp = path.stat()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if not derive:
            require(row["sha256"] == digest, "changed shard")
        hashes.update(bytes.fromhex(digest))
        stamps[start] = (stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)
    return hashes.hexdigest(), stamps


def _checked(directory, start, stamps, reader):
    def check():
        stamp = (directory / f"shard-{start:06d}.npz").stat()
        require((stamp.st_ino, stamp.st_size, stamp.st_mtime_ns) == stamps[start], "replaced shard")

    check()
    rows = reader(directory, start)
    check()
    require(len(rows) == BATCH, "wrong shard size")
    return rows


def perturbation(seed, ordinal):
    """Exactly three of each ten presentations use a perturbed nonempty prefix."""
    group, offset = divmod(ordinal, 10)
    return bool(np.random.default_rng([5752, seed, group]).permutation(10)[offset] < 3)


def encode(code, poses, entropy, states=None, perturbed=False):
    obs, index = readable.present(poses, entropy, return_index=True)
    pixels, bank, hints, anchors = program._input(obs)
    category = 0
    if states is not None:
        stock, _, pose = readable.split(code)
        candidates = [(action, pair) for changed, action, pair in states if changed == perturbed]
        require(bool(candidates), "missing prefix states")
        rng = np.random.default_rng([5753, *entropy])
        choice = int(rng.integers(len(candidates) + int(not perturbed)))
        if choice == len(candidates):
            action = []
            feedback = np.full_like(pixels, np.nan)
            category = 1
        else:
            action, pair = candidates[choice]
            render = pair[index]()
            require(
                np.array_equal(render["center_mm"], obs["center_mm"])
                and float(render["pitch_mm"]) == float(obs["pitch_mm"]),
                "misregistered feedback",
            )
            feedback = program.feedback_pixels(render, bank)
            require(np.isfinite(feedback).any(), "empty prefix render")
            require(
                not action
                or (
                    len(action) <= 2
                    and action[0][0] in program.CUTS
                    and (len(action) == 1 or action[1][0] in program.PATTERNS)
                ),
                "expected one action",
            )
            category = 2 + int(bool(action)) + 2 * int(perturbed)
        code = [*stock, *action, *pose]
        pixels = np.concatenate([pixels, feedback])
    return (pixels, bank.astype(np.float32), hints, anchors, program._targets(code, bank)), category


class Presentations(torch.utils.data.Dataset):
    """One indexed batch per shard. No camera draw survives into another presentation."""

    def __init__(self, source, prefix, stamps, arm, count, seed, attempt, skip):
        self.source, self.prefix, self.stamps = source, prefix, stamps
        self.seed = seed
        self.entropy = [5754, ord(arm), count, seed, attempt]
        self.order = schedule(count, seed)
        self.skip = skip

    def __len__(self):
        return len(self.order) - self.skip

    def __getitem__(self, index):
        rest_cpu()
        step = index + self.skip
        start = int(self.order[step])
        rows = _checked(self.source, start, self.stamps[0], readable.load)
        states = (
            _checked(self.prefix, start, self.stamps[1], readable.load_prefix)
            if self.prefix
            else [None] * BATCH
        )
        examples = []
        categories = np.zeros(6, dtype=np.int64)
        for i, ((code, poses), prefix) in enumerate(zip(rows, states, strict=True)):
            if i % 16 == 0:
                rest_cpu()
            ordinal = step * BATCH + i
            entropy = [*self.entropy, ordinal, 1]
            tensors, category = encode(
                code,
                poses,
                entropy,
                prefix,
                prefix is not None and perturbation(self.seed, ordinal),
            )
            examples.append(tensors)
            categories[category] += 1
        return [
            torch.from_numpy(np.stack(items)) for items in zip(*examples, strict=True)
        ], categories


def _worker(_):
    disable_crash_dumps()
    torch.set_num_threads(1)


def _host(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {key: _host(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_host(value) for value in obj]
    return obj


def _resume(state, plan):
    previous = torch.load(state, map_location="cpu", weights_only=True)
    require(previous["plan"] == plan, "different training plan")
    record = previous["record"]
    require(
        0 < record["steps"] * BATCH == sum(record["categories"]) <= TOTAL
        and record["history"][-1]["step"] == record["steps"],
        "invalid checkpoint position",
    )
    return previous


def allocation_fraction(total_bytes):
    # Leave room for non-allocator CUDA context overhead on larger devices.
    require(total_bytes > 0, "invalid device capacity")
    return min(0.65, 5_250_000_000 / total_bytes)


def _train(args):
    source, output = args.source, args.output
    arm, count, seed = args.arm, args.count, args.seed
    name = f"{arm}-{count}-{seed}"
    if args.timing:
        name = "timing-" + name
    final = output / f"{name}.pt"
    state = output / f"state-{name}.pt"
    require(
        not final.exists() and not (args.timing and final.with_suffix(".json").exists()),
        "result exists",
    )
    require((arm == "B") == bool(args.prefix), "only B requires --prefix")
    budget = Ledger(output / "gpu-seconds")
    cooler = Cooling()
    require(torch.cuda.is_available(), "local CUDA required")
    print("verifying source", name, flush=True)
    sources = [
        binding(path, count, derive=args.derive_binding) for path in (source, args.prefix) if path
    ]
    plan = dict(
        version=program.ONLINE_VERSION,
        arm=arm,
        programs=count,
        seed=seed,
        examples=TOTAL,
        batch_size=BATCH,
        sha256=[digest for digest, _ in sources],
    )
    previous = None
    record = dict(
        steps=0,
        seconds=0.0,
        cooling=0.0,
        trainer_cpu_rest=0.0,
        peak_celsius=0,
        peak_allocated_bytes=0,
        peak_reserved_bytes=0,
        categories=[0] * 6,
        history=[],
    )
    if state.exists() and not args.timing:
        previous = _resume(state, plan)
        record = previous["record"]
    # A restart may replay optimizer steps after the last checkpoint. Advance
    # the sensor stream even then. Worker prefetch cannot reuse a previous draw.
    counter = output / f"attempt-{name}"
    attempt = int(counter.read_text()) + 1 if counter.exists() else 0
    _write(counter, str(attempt))
    dataset = Presentations(
        source,
        args.prefix,
        [stamps for _, stamps in sources],
        arm,
        count,
        seed,
        attempt,
        record["steps"],
    )
    if args.timing:
        # Distinct entropy domain even when checking the same seed. No optimizer
        # snapshot, final weights or panel result survives a timing check.
        dataset.entropy.insert(0, 5755)
        dataset = torch.utils.data.Subset(dataset, range(TIMING_STEPS))
    loader = iter(
        torch.utils.data.DataLoader(
            dataset,
            batch_size=None,
            num_workers=args.workers,
            worker_init_fn=_worker,
            multiprocessing_context="spawn" if args.workers else None,
            pin_memory=True,
            prefetch_factor=1 if args.workers else None,
        )
    )
    start = budget.used
    carried = record["seconds"]
    cooled = record["cooling"]
    coolstart = time.monotonic()
    record["trainer_cpu_rest"] += rest_cpu()
    cooler.wait()
    with budget.charge():
        torch.cuda.set_per_process_memory_fraction(
            allocation_fraction(torch.cuda.get_device_properties(0).total_memory)
        )
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(seed)
        model = program.Program(128, arm=arm).cuda()
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        require(5_000_000 <= parameters <= 8_000_000, "parameter budget")
        optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01, fused=True)
        if previous is not None:
            model.load_state_dict(previous["weights"], strict=True)
            optimizer.load_state_dict(previous["optimizer"])
    running = []
    for batch, categories in loader:
        record["trainer_cpu_rest"] += rest_cpu()
        cooler.wait()
        step = record["steps"] + 1
        with budget.charge():
            progress = (step - 1) * BATCH / TOTAL
            decay = max(0.0, (progress - 0.65) / 0.35)
            optimizer.param_groups[0]["lr"] = (
                0.00035 * min(1.0, step / 150) * (0.08 + 0.92 * (1 + math.cos(math.pi * decay)) / 2)
            )
            optimizer.zero_grad(set_to_none=True)
            tensors = [item.cuda(non_blocking=True) for item in batch]
            loss = program.loss(model, *tensors)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            running.append(float(loss.detach()))
        record["steps"] = step
        record["categories"] = (np.asarray(record["categories"]) + categories.numpy()).tolist()
        if (
            step == 1
            or step % PERIOD == 0
            or step * BATCH == TOTAL
            or (args.timing and step % 10 == 0)
        ):
            if not args.timing:
                with budget.charge():
                    weights = _host(model.state_dict())
                    optim = _host(optimizer.state_dict())
            record.update(
                seconds=carried + budget.used - start,
                cooling=cooled + cooler.seconds,
                peak_celsius=max(record["peak_celsius"], cooler.peak),
                peak_allocated_bytes=max(
                    record["peak_allocated_bytes"], torch.cuda.max_memory_allocated()
                ),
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
                trainer_cpu_rest_seconds=record["trainer_cpu_rest"],
                session_wall_seconds=time.monotonic() - coolstart,
                peak_celsius=record["peak_celsius"],
                peak_reserved_bytes=record["peak_reserved_bytes"],
            )
            require(math.isfinite(event["loss"]), "nonfinite training loss")
            record["history"].append(event)
            if not args.timing:
                _save(state, dict(plan=plan, record=record, weights=weights, optimizer=optim))
            budget.settle()
            print(json.dumps(event), flush=True)
            running.clear()
    if args.timing:
        require(record["steps"] == TIMING_STEPS, "incomplete timing check")
        _write(final.with_suffix(".json"), json.dumps(record, indent=2, allow_nan=False) + "\n")
        return
    require(record["steps"] * BATCH == sum(record["categories"]) == TOTAL, "incomplete training")
    if arm == "B":
        require(sum(record["categories"][4:]) == 3 * TOTAL // 10, "wrong perturbation fraction")
    with budget.charge():
        weights = _host(model.state_dict())
    budget.settle()
    summary = dict(
        plan,
        **record,
        parameters=parameters,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        resolution=128,
        ledger=budget.used,
    )
    staging = output / f"check-{name}.pt"
    _save(
        staging,
        dict(
            version=program.ONLINE_VERSION,
            arm=arm,
            operations=list(program.OPS),
            weights=weights,
            summary=summary,
        ),
    )
    program.load(staging)
    _write(final.with_suffix(".json"), json.dumps(summary, indent=2, allow_nan=False) + "\n")
    staging.replace(final)
    print("complete", name, "cumulative GPU seconds", budget.used, flush=True)


def validate_size(count, timing):
    require(
        count in SIZES or (timing and count == TIMING_STEPS * BATCH),
        "small prefix is only valid for a timing check",
    )


def train(args):
    validate_size(args.count, args.timing)
    os.umask(0o077)
    disable_crash_dumps()
    torch.set_num_threads(1)
    require(args.seed >= 0 and args.workers >= 0, "invalid seed or workers")
    output = args.output.resolve()
    if not output.exists():
        private_output(output)
    require(
        not any((p / ".git").exists() for p in (output, *output.parents)), "private output required"
    )
    with (output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "output", type=Path, help="shared private directory for all arms and the GPU ledger"
    )
    parser.add_argument("--arm", choices=("A", "B", "C"), required=True)
    parser.add_argument(
        "--count",
        type=int,
        choices=(TIMING_STEPS * BATCH, *SIZES),
        required=True,
        help="2560 is available only for --timing",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument(
        "--derive-binding",
        action="store_true",
        help="derive the aggregate from ordered synthetic shards without a local manifest; verify against the sealed release before scoring",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--timing",
        action="store_true",
        help="charge 40 disposable steps with a distinct sensor stream and discard all weights",
    )
    train(parser.parse_args())
