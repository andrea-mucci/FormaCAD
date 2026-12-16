"""Generate synthetic supervision, fit on a temporary RunPod and verify offline."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from formacad.data import design_requests, private_io
from formacad.data.design_schema import ASSEMBLY_FIELDS, ASSEMBLY_OPS, FIELDS, OPS
from formacad.models import design_text as text

COUNT = 60_000
SEEDS = (6500, 6501, 6502)
BATCH = 256
EPOCHS = 8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release():
    """Fingerprint text, every annotated token role and every graph in training order."""
    examples, requests, counts = [], [], Counter()
    sha = hashlib.sha256()
    for i in range(COUNT):
        item = design_requests.example(i)
        request = text.parse(item.text)
        if len(item.roles) != len(request.numbers):
            raise ValueError(f"number alignment at training index {i}")
        graph = item.target
        if graph and text.assemble(request, graph.ops, item.roles).program != graph:
            raise ValueError(f"copy mismatch at training index {i}")
        key = "+".join(graph.ops) if graph else "ask"
        counts[key] += 1
        row = [item.text, item.roles, graph.to_dict() if graph else None]
        sha.update((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
        examples.append(item)
        requests.append(request)
    vocab = text.vocabulary(requests)
    receipt = dict(
        count=COUNT,
        counts=dict(counts),
        digest=sha.hexdigest(),
        vocab=vocab,
        length=max(len(x.tokens) for x in requests),
    )
    return examples, requests, receipt


def tensors(examples, requests, receipt, *, extended=False):
    names = text.ASSEMBLY_ROLES if extended else text.ROLES
    ops = ASSEMBLY_OPS if extended else OPS
    words = text.encode(requests, receipt["vocab"], receipt["length"])
    roles = torch.full_like(words, -100)
    operations, asked = [], []
    for i, (item, request) in enumerate(zip(examples, requests, strict=True)):
        if item.target:
            roles[i, list(request.positions)] = torch.tensor([names.index(k) for k in item.roles])
        operations.append([int(bool(item.target and op in item.target.ops)) for op in ops])
        asked.append(int(item.target is None))
    return words, roles, torch.tensor(operations).float(), torch.tensor(asked).float()


def objective(output, roles, operations, asked):
    mask = 1 - asked
    op_loss = F.binary_cross_entropy_with_logits(
        output.operations, operations, reduction="none"
    ).mean(-1)
    role_loss = F.cross_entropy(output.roles.flatten(0, 1), roles.flatten(), reduction="sum")
    return (
        3 * (mask * op_loss).sum() / mask.sum().clamp_min(1)
        + role_loss / roles.ne(-100).sum().clamp_min(1)
        + F.binary_cross_entropy_with_logits(output.ask, asked)
    )


def require_worker(temporary):
    if not (
        temporary
        and os.environ.get("RUNPOD_POD_ID")
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("training requires an authorized temporary RunPod GPU")


def _schema(receipt, extended):
    if receipt.get("bindings"):
        if not extended:
            raise ValueError("binding checkpoints require the assembly grammar")
        if receipt.get("grounding"):
            return (
                text.SUBWORD_SCHEMA
                if receipt.get("tokenizer") == "pieces"
                else text.GROUNDING_SCHEMA
            )
        return text.RELATION_SCHEMA if receipt.get("relations") else text.BINDING_SCHEMA
    if receipt.get("clauses"):
        if not extended:
            raise ValueError("clause checkpoints require the assembly grammar")
        return text.CLAUSE_SCHEMA
    return text.ASSEMBLY_SCHEMA if extended else text.SCHEMA


def schedule(count=COUNT):
    return dict(
        epochs=EPOCHS,
        batch=BATCH,
        updates=EPOCHS * math.ceil(count / BATCH),
        presentations=EPOCHS * count,
    )


def train(root, data, receipt, seed, *, temporary, extended=False, extra_loss=None, corrupt=None):
    require_worker(temporary)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    count = receipt["count"]
    model = text.Designer(
        len(receipt["vocab"]),
        extended=extended,
        bindings=receipt.get("bindings", False),
        relations=receipt.get("relations", False),
        grounding=receipt.get("grounding", False),
        piece_vocab=receipt["vocab"] if receipt.get("tokenizer") == "pieces" else None,
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.01, fused=True)
    total = schedule(count)["updates"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0007, total_steps=total, pct_start=0.10, cycle_momentum=False
    )
    history = []
    torch.cuda.synchronize()
    start = time.monotonic()
    for epoch in range(EPOCHS):
        loss_sum = torch.zeros((), device="cuda")
        for index in torch.randperm(count, device="cuda").split(BATCH):
            words, roles, operations, asked, *labels = (t.index_select(0, index) for t in data)
            if corrupt is not None:
                words = corrupt(words)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(words)
                loss = objective(output, roles, operations, asked)
                if extra_loss is not None:
                    loss = loss + extra_loss(output, roles, *labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach() * index.size(0)
        history.append(loss_sum.item() / count)
        if not math.isfinite(history[-1]):
            raise RuntimeError("nonfinite training objective")
        print(
            seed, epoch + 1, round(history[-1], 6), round(time.monotonic() - start, 2), flush=True
        )
    metrics = dict(
        seed=seed,
        seconds=time.monotonic() - start,
        schedule=schedule(count),
        loss=history,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        parameters=sum(p.numel() for p in model.parameters()),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        training=receipt["digest"],
    )
    if receipt.get("grounding"):
        metrics["span_weight"] = receipt["span_weight"]
    if receipt.get("retention"):
        metrics["focus_weight"] = receipt["focus_weight"]
    for key in ("tokenizer", "inventory"):
        if key in receipt:
            metrics[key] = receipt[key]
    path = root / f"{seed}.pt"
    with path.open("xb") as stream:
        torch.save(
            dict(
                schema=_schema(receipt, extended),
                weights=model.cpu().state_dict(),
                fields=ASSEMBLY_FIELDS if extended else FIELDS,
                ops=ASSEMBLY_OPS if extended else OPS,
                vocab=receipt["vocab"],
                metrics=metrics,
            ),
            stream,
        )
    with path.with_suffix(".json").open("x") as stream:
        json.dump(dict(metrics=metrics, sha256=digest(path)), stream, allow_nan=False)


def verify(root, receipt, *, seeds=SEEDS, extended=False):
    if private_io.read_unique(root / "release.json") != receipt:
        raise ValueError("training dataset mismatch")
    models = []
    for seed in seeds:
        path = root / f"{seed}.pt"
        claim = private_io.read_unique(path.with_suffix(".json"))
        if digest(path) != claim["sha256"]:
            raise ValueError("changed model")
        model, meta = text.restore(path)
        row = meta["metrics"]
        if not (
            row == claim["metrics"]
            and row["training"] == receipt["digest"]
            and row.get("span_weight") == receipt.get("span_weight")
            and row.get("focus_weight") == receipt.get("focus_weight")
            and all(row.get(k) == receipt.get(k) for k in ("tokenizer", "inventory"))
            and meta["vocab"] == receipt["vocab"]
            and row["seed"] == seed
            and meta["schema"] == _schema(receipt, extended)
            and model.extended == extended
            and row["schedule"] == schedule(receipt["count"])
            and len(row["loss"]) == EPOCHS
            and all(math.isfinite(x) for x in row["loss"])
            and row["parameters"] == sum(p.numel() for p in model.parameters())
        ):
            raise ValueError("incorrect training record")
        models.append(model)
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--prepare", action="store_true")
    parser.add_argument("--temporary", action="store_true")
    args = parser.parse_args()
    if args.train:
        require_worker(args.temporary)
    private_io.disable_crash_dumps()
    os.umask(0o077)
    torch.set_num_threads(1)
    examples, requests, receipt = release()
    print(
        "training requests",
        COUNT,
        "vocabulary",
        len(receipt["vocab"]),
        "longest",
        receipt["length"],
        receipt["counts"],
        flush=True,
    )
    if args.verify:
        verify(args.root, receipt)
        print("Verified", len(SEEDS), "checkpoints and regenerated training rows")
        return
    private_io.private_output(args.root)
    (args.root / "release.json").write_text(json.dumps(receipt))
    if args.train:
        data = tuple(t.cuda() for t in tensors(examples, requests, receipt))
        for seed in SEEDS:
            train(args.root, data, receipt, seed, temporary=args.temporary)


if __name__ == "__main__":
    main()
