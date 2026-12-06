"""Experimental tunnel-count probe. Never used for primary CAD ranking."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn

from . import grid28, organic16 as o, organic28, recovery23
from .organic16_mesh import check, targets

SCHEMA = "formacad.tunnels28.v1"


def features(arrays):
    mask = np.asarray(arrays["mask"], bool)
    depth = np.asarray(arrays["depth_mm"], float)
    pitch = float(arrays["pitch_mm"])
    check(
        mask.shape == depth.shape == (3, 64, 64) and pitch > 0 and np.isfinite(depth).all(),
        "invalid views",
    )
    return np.concatenate((mask, np.where(mask, depth / (62 * pitch), 0))).astype(np.float32)


def projected(x):
    # A straight line of sight is sufficient for some openings. Occlusion can
    # hide a winding tunnel, and overlapping branches can enclose empty pixels.
    return max(ndi.label(~np.pad(m.astype(bool), 1), np.ones((3, 3)))[1] - 1 for m in x[:3])


def model():
    layers = []
    width = 6
    for channels in (12, 24, 32):
        layers.extend(
            [
                nn.Conv2d(width, channels, 3, padding=1),
                nn.BatchNorm2d(channels),
                nn.SiLU(),
                nn.MaxPool2d(2),
            ]
        )
        width = channels
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, 4))


def train(root, output):
    index = (root / "index.jsonl").read_bytes()
    xs, ys, seen = [], [], set()
    for i, line in enumerate(index.splitlines()):
        row = json.loads(line)
        check(
            row["split"] == "train"
            and row["origin"] == "synthetic"
            and row["recipe"] == organic28.design(i),
            "expected ordered synthetic training recipes",
        )
        check(row["folder"] == f"shape-{i:06}", "unexpected folder")
        path = root / row["folder"] / "observations.npz"
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"],
            "changed training arrays",
        )
        key = row["mesh"]["normalized_sha256"]
        check(key not in seen, "duplicate training shape")
        seen.add(key)
        with np.load(path, allow_pickle=False) as arrays:
            xs.append(features(arrays))
        ys.append(row["recipe"]["through"])
    check(set(ys) == set(range(4)), "missing tunnel class")
    x, y = torch.from_numpy(np.stack(xs)), torch.tensor(ys)
    torch.manual_seed(2804)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24)
    weights = 1 / torch.bincount(y).float()
    for epoch in range(24):
        for idx in torch.randperm(len(y)).split(64):
            loss = nn.functional.cross_entropy(net(x[idx]), y[idx], weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        print(epoch + 1, flush=True)
    output.mkdir(parents=True)
    torch.save(
        dict(
            schema=SCHEMA,
            model=net.state_dict(),
            seen=sorted(seen),
            majority=Counter(ys).most_common(1)[0][0],
            index=o.digest(index),
        ),
        output / "model.pt",
    )


def examples(root, count):
    if root:
        for item in grid28.cohort(root):
            _, tri = grid28.source(root, item)
            meta, arrays = targets(tri)
            yield meta, arrays, recovery23.source_genus(tri)
    else:
        for i in range(count):
            recipe = dict(organic28.design(1000000 + i), lobes=9 + i % 2)
            meta, arrays = organic28.sample(recipe)
            yield meta, arrays, recipe["through"]


@torch.inference_mode()
def evaluate(weights, root, count, output):
    check(not output.exists(), "choose fresh output")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA, "wrong checkpoint")
    net = model().eval()
    net.load_state_dict(state["model"])
    seen = set(state["seen"])
    results = []
    for meta, arrays, actual in examples(root, count):
        key = meta["normalized_sha256"]
        check(key not in seen, "overlapping shape")
        seen.add(key)
        x = features(arrays)
        guess = int(net(torch.from_numpy(x[None])).argmax())
        results.append(
            dict(actual=actual, neural=guess, projection=projected(x), majority=state["majority"])
        )
    check(results, "empty evaluation")
    correct = {
        k: sum(r[k] == r["actual"] for r in results) for k in ("neural", "projection", "majority")
    }
    o.write(
        output,
        dict(
            training=len(state["seen"]),
            parameters=sum(p.numel() for p in net.parameters()),
            population="external" if root else "synthetic_lobes_9_10",
            projects=len(results),
            outside_neural_range=sum(r["actual"] > 3 for r in results),
            correct=correct,
            by_tunnels={
                str(g): dict(
                    total=sum(r["actual"] == g for r in results),
                    correct=sum(r["actual"] == r["neural"] == g for r in results),
                )
                for g in sorted({r["actual"] for r in results})
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--root", required=True, type=Path)
    fit.set_defaults(action=train)
    score = sub.add_parser("evaluate")
    score.add_argument("--weights", required=True, type=Path)
    score.add_argument("--root", type=Path)
    score.add_argument("--count", type=int, default=128)
    score.set_defaults(action=evaluate)
    for p in (fit, score):
        p.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    os.umask(0o077)
    torch.set_num_threads(1)
    args.pop("action")(**args)
