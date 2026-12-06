"""Measure short-sequence editor training capacity locally without loading private examples."""

import argparse
import json
import math
import time

import torch
from torch import nn
import torch.nn.functional as F

from . import joint30 as j
from .organic16_mesh import check

# Match the editor interface. The field, bridge, preprocessing and CAD calls are excluded.
SIZES = {"small": (384, 5), "medium": (768, 6), "wide": (1024, 12)}


def editor(width, depth):
    net = j.Joint("scaled")
    net.text = nn.Embedding(len(j.m.VOCAB) + 2, width, padding_idx=0)
    net.obs = nn.Linear(j.WIDTH, width)
    net.pos = nn.Parameter(torch.zeros(1, net.pos.shape[1], width))
    net.blocks = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(
            width, width // 64, 2 * width, 0.05, "gelu", batch_first=True, norm_first=True
        ),
        depth,
        norm=nn.LayerNorm(width),
        enable_nested_tensor=False,
    )
    net.geometry = nn.Linear(width, net.geometry.out_features)
    net.action = nn.Linear(width, net.action.out_features)
    return net


def budget(seconds_per_step, steps, watts, price_kwh):
    check(
        all(math.isfinite(x) and x >= 0 for x in (seconds_per_step, watts, price_kwh))
        and seconds_per_step > 0
        and type(steps) is int
        and steps > 0,
        "invalid cost assumptions",
    )
    hours = steps * seconds_per_step / 3600
    energy = hours * watts / 1000
    return dict(
        steps=steps,
        hours=hours,
        assumed_wall_watts=watts,
        kwh=energy,
        price_per_kwh=price_kwh,
        electricity_cost=energy * price_kwh,
    )


def measure(width, depth, device, batch, steps):
    check(batch > 0 and steps > 0, "choose positive batch and step counts")
    torch.manual_seed(40)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net = editor(width, depth).train().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    x = torch.randn(batch, j.NOBS, j.WIDTH, device=device)
    x[:, :, 0] = 1
    words = torch.randint(2, len(j.m.VOCAB) + 2, (batch, j.m.LENGTH), device=device)
    target = torch.zeros(batch, dtype=torch.long, device=device)

    def update():
        opt.zero_grad(set_to_none=True)
        a, s, lobes, p = net(x, words)
        loss = sum(F.cross_entropy(h, target) for h in (a, s, lobes)) + p.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()

    for _ in range(3):
        update()
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.monotonic()
    for _ in range(steps):
        update()
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = (time.monotonic() - start) / steps
    return dict(
        synthetic_editor_only=True,
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        parameters=sum(p.numel() for p in net.parameters()),
        width=width,
        depth=depth,
        precision="float32",
        batch=batch,
        sequence_length=net.pos.size(1),
        measured_steps=steps,
        seconds_per_step=seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=SIZES, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--planned-steps", type=int, default=10000)
    p.add_argument("--wall-watts", type=float, required=True)
    p.add_argument("--price-kwh", type=float, required=True)
    a = p.parse_args()
    result = measure(*SIZES[a.size], a.device, a.batch, a.steps)
    result["illustration"] = budget(
        result["seconds_per_step"], a.planned_steps, a.wall_watts, a.price_kwh
    )
    print(json.dumps(result, indent=2, allow_nan=False))
