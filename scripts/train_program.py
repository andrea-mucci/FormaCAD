"""Fit the shared program decoder from ordered private camera shards on one CUDA GPU.

Training starts from scratch. Arrival blocks are followed by full-corpus
shuffles. A persistent cumulative clock covers all seeds and survives restarts.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from formacad.data import programs
from formacad.data.camera import CAMERA_FIELDS
from formacad.data.private_io import private_output
from formacad.kernel.axial_program import require
from formacad.models import program

SEEDS = (5601, 5602, 5603)
BLOCK = 2048
BATCH = 64
ARRIVAL = 6
SHUFFLED = 18
LIMIT = 6 * 3600 - 300  # reserve five minutes for the disposable timing check
FIELDS = ("pixels", "values", "hints", "anchors", "targets")


def encode(rows, views, index):
    """Optional synthetic hints after the first 2,000 camera-only diagnostic cases."""
    rng = np.random.default_rng([index, 5600])
    request = rows[rng.integers(len(rows) - 1)][0] if index >= 2000 and rng.random() < 0.1 else ""
    supplied = []
    if index >= 2000 and rng.random() < 0.1:
        dimensions = [
            value
            for op, *args in rows
            for field, value in zip(program.SPEC[op], args, strict=True)
            if field not in ("face", "count", "angle")
        ]
        supplied = rng.choice(dimensions, size=min(len(dimensions), 4), replace=False)
    pixels, bank, hints, anchors = program._input(views, request, supplied)
    return (
        pixels,
        bank.astype(np.float32),
        hints.astype(np.int64),
        anchors,
        program._targets(rows, bank),
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_shard(path, cache, start):
    out = cache / path.name
    signature = digest(path)
    if out.exists():
        with np.load(out, allow_pickle=False) as data:
            require(
                str(data["sha"]) == signature and str(data["version"]) == program.VERSION,
                "stale training cache",
            )
            return int(data["count"]), signature
    with np.load(path, allow_pickle=False) as data:
        views = {field: data[field] for field in CAMERA_FIELDS}
        rows = data["program"]
    require(views["mask"].shape[1:] == (3, 128, 128), "expected 128 training grid")
    examples = []
    for i, text in enumerate(rows):
        code = json.loads(text)
        require(
            not programs.holdouts(code),
            "reserved combination in training",
        )
        examples.append(encode(code, {k: v[i] for k, v in views.items()}, start + i))
    arrays = dict(zip(FIELDS, map(np.stack, zip(*examples, strict=True)), strict=True))
    partial = out.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez(stream, sha=signature, version=program.VERSION, count=len(rows), **arrays)
    partial.replace(out)
    return len(rows), signature


def blocks(source, cache, count, wait, prepared=False):
    """Keep shard boundaries, including the short last shard of the first release."""
    start = 0
    while start < count:
        files = []
        size = 0
        while size < BLOCK and start < count:
            path = source / f"shard-{start:06d}.npz"
            while wait and not path.exists():
                time.sleep(5)
            while wait and prepared and not (cache / path.name).exists():
                time.sleep(5)
            require(not prepared or (cache / path.name).exists(), "missing prepared shard")
            n, sha = cache_shard(path, cache, start)
            require(0 < n <= programs.SHARD and start + n <= count, "unexpected shard size")
            files.append((cache / path.name, sha))
            size += n
            start += n
        yield files


def read(files, size):
    """Allocate once so the final shuffle needs only one copy of the corpus."""
    start = 0
    batch = None
    for path, _ in files:
        with np.load(path, allow_pickle=False) as data:
            arrays = [torch.from_numpy(data[key]) for key in FIELDS]
            if batch is None:
                batch = tuple(item.new_empty((size, *item.shape[1:])) for item in arrays)
            stop = start + len(arrays[0])
            for dest, src in zip(batch, arrays, strict=True):
                dest[start:stop].copy_(src)
            start = stop
    require(start == size, "incomplete cache")
    return batch


def save(payload, path):
    partial = path.with_suffix(".partial")
    torch.save(payload, partial)
    partial.replace(path)


class Budget:
    """Charge active training wall time, prepaying short intervals for interrupted runs."""

    def __init__(self, path, limit=LIMIT):
        self.path = path
        self.limit = limit
        self.used = float(path.read_text()) if path.exists() else 0.0
        require(0 <= self.used < limit, "training budget exhausted")
        self.paid = self.used

    def check(self, start, finish=False):
        elapsed = self.used + time.perf_counter() - start
        if not finish and elapsed + 5 < self.paid:
            return
        self.paid = elapsed if finish else min(self.limit, elapsed + 60)
        require(elapsed + (0 if finish else 5) < self.limit, "training budget exhausted")
        temp = self.path.with_suffix(".partial")
        temp.write_text(str(self.paid))
        temp.replace(self.path)
        if finish:
            self.used = elapsed


def update(output, seed, index, batch, epochs, total, corpus, budget):
    """Resume only at a complete block boundary with identical preceding data."""
    path = output / f"state-{seed}.pt"
    torch.manual_seed(seed)
    record = dict(step=0, examples=0, seconds=0.0, allocated=0, reserved=0, history=[])
    prior = None
    if path.exists():
        prior = torch.load(path, map_location="cpu", weights_only=True)
        require(
            prior["total"] == total and prior["version"] == program.VERSION,
            "different training plan",
        )
        record = prior["record"]
        if index < len(record["history"]):
            require(record["history"][index]["corpus"] == corpus, "changed training block")
            return
    require(len(record["history"]) == index, "noncontiguous training")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    budget.check(start)
    model = program.Program(resolution=128).cuda()
    require(
        5_000_000 <= sum(p.numel() for p in model.parameters()) <= 5_722_896, "parameter budget"
    )
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01, fused=True)
    if prior is not None:
        model.load_state_dict(prior["weights"])
        optimizer.load_state_dict(prior["optimizer"])
    rng = torch.Generator().manual_seed(seed + 10000 * index)
    size = len(batch[0])
    running = torch.zeros((), device="cuda")
    for _ in range(epochs):
        for indices in torch.randperm(size, generator=rng).split(BATCH):
            budget.check(start)
            step = record["step"] + 1
            progress = record["examples"] / total
            decay = max(0.0, (progress - 0.65) / 0.35)
            lr = (
                0.00035 * min(1.0, step / 150) * (0.08 + 0.92 * (1 + math.cos(math.pi * decay)) / 2)
            )
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            tensors = [item.index_select(0, indices).cuda(non_blocking=True) for item in batch]
            loss = program.loss(model, *tensors)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.detach() * len(indices)
            record["step"] = step
            record["examples"] += len(indices)
    torch.cuda.synchronize()
    budget.check(start, finish=True)
    seconds = time.perf_counter() - start
    average = float(running) / (epochs * size)
    require(math.isfinite(average), "nonfinite training loss")
    record["seconds"] += seconds
    record["allocated"] = max(record["allocated"], torch.cuda.max_memory_allocated())
    record["reserved"] = max(record["reserved"], torch.cuda.max_memory_reserved())
    record["history"].append(dict(corpus=corpus, loss=average, seconds=seconds))
    save(
        dict(
            version=program.VERSION,
            total=total,
            record=record,
            weights=model.state_dict(),
            optimizer=optimizer.state_dict(),
        ),
        path,
    )
    print(
        json.dumps(
            dict(
                seed=seed,
                block=index,
                examples=record["examples"],
                loss=average,
                seconds=record["seconds"],
            )
        ),
        flush=True,
    )


def prepare(args):
    """Encode independent published shards in parallel, then verify continuity."""
    completed = set()
    rows = 0
    with ProcessPoolExecutor(args.prepare_workers) as pool:
        while rows < args.count:
            pending = [
                path
                for path in sorted(args.source.glob("shard-*.npz"))
                if path not in completed and int(path.stem.split("-")[1]) < args.count
            ]
            if not pending:
                require(args.wait, "missing source shards")
                time.sleep(5)
                continue
            jobs = [
                pool.submit(cache_shard, path, args.cache, int(path.stem.split("-")[1]))
                for path in pending
            ]
            for job in jobs:
                rows += job.result()[0]
                print("prepared", rows, flush=True)
            completed.update(pending)
    list(blocks(args.source, args.cache, args.count, False, True))


def train(args):
    os.umask(0o077)
    torch.set_num_threads(1)
    require(
        args.count > 0 and (args.prepare_only or torch.cuda.is_available()),
        "positive count and local CUDA required",
    )
    for path in (args.cache, args.output):
        if not path.exists():
            private_output(path)
        require(
            not any((p / ".git").exists() for p in (path.resolve(), *path.resolve().parents)),
            "private output required",
        )
    if args.prepare_only:
        return prepare(args)
    previous = []
    index = 0
    total = args.count * (ARRIVAL + SHUFFLED)
    budget = Budget(args.output / "training-seconds")

    def run(files, epochs):
        nonlocal index
        batch = read(files, min(BLOCK, args.count - index * BLOCK))
        corpus = hashlib.sha256("".join(sha for _, sha in files).encode()).hexdigest()
        for seed in SEEDS:
            update(args.output, seed, index, batch, epochs, total, corpus, budget)
        index += 1

    for files in blocks(args.source, args.cache, args.count, args.wait, args.prepared):
        previous.append(files)
        run(files, ARRIVAL)
    if args.wait:
        while not list(args.source.glob(f"manifest-*-{args.count}.json")):
            time.sleep(5)
    programs.verify(args.source, args.count)
    for files in previous:
        for path, sha in files:
            require(digest(args.source / path.name) == sha, "source changed during training")
    files = [item for block in previous for item in block]
    batch = read(files, args.count)
    corpus = hashlib.sha256("".join(sha for _, sha in files).encode()).hexdigest()
    for seed in SEEDS:
        for epoch in range(SHUFFLED):
            update(args.output, seed, index + epoch, batch, 1, total, corpus, budget)
        state = torch.load(args.output / f"state-{seed}.pt", map_location="cpu", weights_only=True)
        record = state["record"]
        require(record["examples"] == total, "incomplete training")
        model = program.Program()
        model.load_state_dict(state["weights"])
        summary = dict(
            seed=seed,
            resolution=128,
            arrival_passes=ARRIVAL,
            shuffled_passes=SHUFFLED,
            batch_size=BATCH,
            programs=args.count,
            examples=record["examples"],
            steps=record["step"],
            parameters=sum(p.numel() for p in model.parameters()),
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            seconds=record["seconds"],
            peak_allocated_bytes=record["allocated"],
            peak_reserved_bytes=record["reserved"],
        )
        save(
            dict(
                version=program.VERSION,
                operations=list(program.OPS),
                weights=model.state_dict(),
                summary=summary,
            ),
            args.output / f"{seed}.pt",
        )
        program.load(args.output / f"{seed}.pt")
        (args.output / f"{seed}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--count", type=int, default=24000)
    parser.add_argument(
        "--wait", action="store_true", help="wait for atomic shards and sealed release"
    )
    parser.add_argument("--prepare-workers", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="encode camera shards concurrently in a separate invocation",
    )
    mode.add_argument(
        "--prepared", action="store_true", help="consume shards written by --prepare-only"
    )
    train(parser.parse_args())
