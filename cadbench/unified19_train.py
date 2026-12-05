"""Private from-scratch training on a fixed, previously reviewed development split."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from . import organic16 as o
from . import unified19 as u
from .unified19_data import arrays, read

SEED = 1901
STEPS = 400
MASKS = torch.tensor(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 1, 1]], dtype=torch.bool
)


def symmetric(a, b, positive, temp):
    logits = a @ b.T / temp
    # Every compatible item gets equal target mass. Repeated descriptions are positives.
    weights = positive.float() / positive.sum(1, keepdim=True)
    return (F.cross_entropy(logits, weights) + F.cross_entropy(logits.T, weights.T)) / 2


def fit(stats, labels, steps=STEPS):
    torch.manual_seed(SEED)
    model = u.Unified()
    data = torch.as_tensor(stats, dtype=torch.float32)
    n, r = data.shape[:2]
    model.center.copy_(data.mean((0, 1, 2)))
    model.scale.copy_(data.std((0, 1, 2), unbiased=False).clamp_min(0.03))
    classes = torch.tensor([u.attributes(s) for s in labels])
    phrases = torch.tensor([[u.tokens(u.caption(s, j)) for j in [0, 1]] for s in labels])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    for step in range(steps):
        ids = torch.randperm(n)[:32]
        size = len(ids)
        x = torch.stack([data[ids, torch.randint(r, (size,)), j] for j in (0, 1)], dim=1)
        words = phrases[ids, torch.randint(2, (size,))]
        # Drop one word on a subset of examples to support partial descriptions.
        drop = torch.rand(size) < 0.15
        words[drop, torch.randint(4, (int(drop.sum()),))] = 0
        vectors = model(
            x.repeat(len(MASKS), 1, 1),
            words.repeat(len(MASKS), 1),
            MASKS.repeat_interleave(size, dim=0),
        )
        p, v, t, pt, vt, pv, all_three = vectors.chunk(len(MASKS))
        exact = torch.eye(size, dtype=torch.bool)
        same = (classes[ids, None] == classes[ids][None]).all(-1)
        geometry = (
            symmetric(p, v, exact, 0.009)
            + symmetric(pt, v, exact, 0.009)
            + symmetric(vt, p, exact, 0.009)
        ) / 3
        language = sum(symmetric(t, g, same, 0.032) for g in (p, v, pv)) / 3
        reconstruction = (1 - (all_three * t).sum(-1)).mean()
        objective = geometry + language + 0.25 * reconstruction
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            print("Update", step + 1, "loss", round(objective.item(), 5), flush=True)
    return model.eval()


def verify(cache):
    manifest = read(cache / "manifest.json")
    # Relocate a private cache without rewriting the signed-off split or its hashes.
    previous = cache.resolve() / manifest["previous"]
    manifest["previous"] = str(previous)
    o.check(
        o.digest((previous / "split.json").read_bytes()) == manifest["split_sha256"],
        "changed split",
    )
    ledger = read(previous / "split.json")
    for item in ledger["inventories"]:
        roots = manifest.get("inventory_roots", {})
        if item["sha256"] in roots:
            item["path"] = str(cache.resolve() / roots[item["sha256"]])
        path = Path(item["path"]) / "inventory.jsonl"
        o.check(
            o.digest(path.read_bytes()) == item["sha256"], "review changed, rebuild observations"
        )
    for k in ledger["train"]:
        row = ledger["accepted"][k]
        o.validate(row)
        o.check(
            row.get("intended_use") != "evaluation_only" and row["split"] == "train",
            "excluded training source",
        )
    return manifest, ledger


def run(cache, output):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest, ledger = verify(cache)
    stats, labels = arrays(cache, "train")
    o.check(len(stats) == len(labels) == len(ledger["train"]), "training count mismatch")
    model = fit(stats, labels)
    path = output / "model.pt"
    torch.save(
        dict(
            schema=u.SCHEMA,
            vocab=u.VOCAB,
            model=model.state_dict(),
            private=True,
            split_sha256=manifest["split_sha256"],
            training_sha256=manifest["digests"]["train"],
        ),
        path,
    )
    report = dict(
        schema=u.SCHEMA,
        seed=SEED,
        updates=STEPS,
        training_objects=len(stats),
        training_classes=len(set(map(u.attributes, labels))),
        training_poses=stats.shape[1],
        parameters=sum(p.numel() for p in model.parameters()),
        weights_sha256=o.digest(path.read_bytes()),
        split_sha256=manifest["split_sha256"],
        training_sha256=manifest["digests"]["train"],
        supervision="Synthetic geometric attributes only. No human prompts, source captions, filenames or object names.",
    )
    o.write(output / "training.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.cache, args.output)
