"""Train from scratch on synthetic training observations only. Select by validation loss."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from formacad.data import axial_examples
from formacad.models import axial
from formacad.data.visible_samples import from_rays


def private_output(path):
    resolved = path.resolve()
    if resolved.is_relative_to(Path(__file__).resolve().parents[2]) or any(
        (parent / ".git").exists() for parent in (resolved, *resolved.parents)
    ):
        raise ValueError("choose a fresh destination outside version control")
    path.mkdir(mode=0o700, parents=True)


def fingerprint(root):
    manifest = root / "manifest.json"
    if axial_examples.digest(manifest) != (root / "manifest.sha256").read_text().strip():
        raise ValueError("changed release")
    meta = json.loads(manifest.read_text())
    if (
        meta["version"] != axial_examples.VERSION
        or meta["private"] is not True
        or meta["counts"] != axial_examples.COUNTS
    ):
        raise ValueError("wrong release")
    digest = hashlib.sha256()
    for split in ("train", "validation"):
        for i in range(axial_examples.COUNTS[split]):
            with (root / split / f"{i}.npz").open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256")
                if actual.hexdigest() != meta["files"][split][i]:
                    raise ValueError("changed training inputs")
                digest.update(actual.digest())
    return digest.hexdigest()


def tensors(root, split, device, rays_only=False):
    if split not in ("train", "validation"):
        raise ValueError("training cannot read evaluation cases")
    rows = []
    for i in range(axial_examples.COUNTS[split]):
        program, obs = axial_examples.load(root, split, i)
        if rays_only:
            obs = from_rays(obs, [4406 if split == "train" else 4407, i])
        rows.append((*axial.features(obs), axial.target(program)))
    return tuple(torch.stack(col).to(device) for col in zip(*rows, strict=True))


def fit(train, validation, seed, epochs, device):
    torch.manual_seed(seed)
    net = axial.AxialEncoder().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    best = None
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(len(train[0]), device=device).split(32):
            *inputs, truth = (item[ids] for item in train)
            optimizer.zero_grad(set_to_none=True)
            loss = axial.loss(net(*inputs), truth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        net.eval()
        with torch.inference_mode():
            score = float(axial.loss(net(*validation[:-1]), validation[-1]))
        if not torch.isfinite(torch.tensor(score)):
            raise ValueError("nonfinite validation score")
        if best is None or score < best["validation_loss"]:
            best = dict(
                seed=seed,
                epoch=epoch + 1,
                validation_loss=score,
                parameters=sum(p.numel() for p in net.parameters()),
                weights={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            )
    return best


def run(root, output, device, epochs=60, rays_only=False):
    if epochs < 1:
        raise ValueError("positive epoch count required")
    private_output(output)
    start = time.monotonic()
    stamp = fingerprint(root)
    train, validation = (tensors(root, s, device, rays_only) for s in ("train", "validation"))
    results = []
    for seed in (4401, 4402):
        best = fit(train, validation, seed, epochs, device)
        torch.save(
            dict(
                **best,
                schema=axial.SCHEMA,
                private=True,
                training_sha256=stamp,
                epochs=epochs,
                rays_only=rays_only,
            ),
            output / f"{seed}.pt",
        )
        results.append({k: v for k, v in best.items() if k != "weights"})
    if fingerprint(root) != stamp:
        raise ValueError("training data changed")
    report = dict(
        fits=results,
        rays_only=rays_only,
        epochs=epochs,
        train=len(train[0]),
        validation=len(validation[0]),
        device=device,
        seconds=time.monotonic() - start,
    )
    (output / "training.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument(
        "--rays-only",
        action="store_true",
        help="Derive training and validation samples exclusively from visible rays.",
    )
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
