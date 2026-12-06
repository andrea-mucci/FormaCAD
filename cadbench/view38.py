"""Train the joint editor with optional underside evidence and calibrate acquisition."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import joint37 as q, view38_data as data
from .organic16_mesh import check

SCHEMA = "formacad.view38.v1"
MODES = ("initial", "extra")


@torch.inference_mode()
def states(net, x):
    words = torch.zeros(len(x), q.m.LENGTH, dtype=torch.long)
    logits = torch.cat(
        [net(a, b)[1] for a, b in zip(torch.as_tensor(x).split(64), words.split(64), strict=True)]
    )
    check(torch.isfinite(logits).all(), "nonfinite state scores")
    return logits.softmax(1).max(1)


def threshold(confidence, initial_error, extra_error, cost=0.1):
    """Minimize calibration state errors plus the specified cost per additional view."""
    c, a, b = map(np.asarray, (confidence, initial_error, extra_error))
    check(
        c.ndim == 1
        and c.size
        and c.shape == a.shape == b.shape
        and np.isfinite(c).all()
        and ((c >= 0) & (c <= 1)).all()
        and a.dtype == b.dtype == bool
        and 0 <= cost <= 1,
        "invalid calibration",
    )

    def risk(t):
        request = c <= t
        return (int(np.where(request, b, a).sum()) + cost * int(request.sum()), int(request.sum()))

    return float(min([-1.0, *np.unique(c).tolist()], key=risk))


def calibrate_view(net, cal):
    truth = np.array([q.j.STATES.index((r["channels"], r["through"])) for _, r in cal["initial"]])
    c, a = states(net, np.stack([x for x, _ in cal["initial"]]))
    _, b = states(net, np.stack([x for x, _ in cal["extra"]]))
    return threshold(c.numpy(), a.numpy() != truth, b.numpy() != truth)


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(
        obj["schema"] == SCHEMA
        and obj["vocab"] == q.m.VOCAB
        and tuple(obj["actions"]) == q.m.ACTIONS,
        "incompatible view checkpoint",
    )
    t, h, v = (float(obj[k]) for k in ("temperature", "threshold", "view_threshold"))
    check(0.1 <= t <= 10 and 0 <= h <= 1.01 and (v == -1 or 0 <= v <= 1), "invalid thresholds")
    net = q.j.Joint(obj["size"])
    net.load_state_dict(obj["weights"])
    check(all(torch.isfinite(p).all() for p in net.parameters()), "nonfinite checkpoint")
    return (net.eval(), t, h), v


def train(root, prior, output, device, updates, seeds):
    splits = data.read(root)
    check(len(set(seeds)) == len(seeds) > 0, "duplicate or missing seeds")
    output.mkdir(parents=True, exist_ok=False)
    hashes = {k: q.tools34.digest(root / f"{k}.npz") for k in splits}
    for seed in seeds:
        src = prior / f"joint-{seed}.pt"
        start = time.monotonic()
        net = q.fit(q.load(src)[0], splits["train"], seed, updates, device, modes=MODES)
        seconds = time.monotonic() - start
        cal = splits["cal"]
        t, h = q.base.calibrate(*q.base.infer(net, cal["initial"] + cal["extra"], q.base.CAL)[:3])
        v = calibrate_view(net, cal)
        meta = dict(
            schema=SCHEMA,
            size=net.size,
            vocab=q.m.VOCAB,
            actions=q.m.ACTIONS,
            temperature=t,
            threshold=h,
            view_threshold=v,
            seed=seed,
            updates=updates,
            device=device,
            torch=str(torch.__version__),
            seconds=seconds,
            source=q.tools34.digest(src),
            data=hashes,
        )
        with (output / f"view-{seed}.pt").open("xb") as f:
            torch.save(dict(meta, weights=net.state_dict()), f)
        q.tools34.save(output / f"fit-{seed}.json", meta)
        print(seed, seconds, t, h, v, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "prior", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    p.add_argument("--updates", type=int, default=1600)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    train(**vars(p.parse_args()))
