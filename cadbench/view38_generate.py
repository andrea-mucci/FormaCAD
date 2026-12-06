"""Request evidence or export a reviewable draft and optional channel edit proposal."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import view38 as v
from .organic16_mesh import check
from .revise38 import artifacts

q = v.q


def select(net, limit, arrays, bottom=None, force=False):
    x = q.data.observe(arrays, partial=True)
    confidence = float(v.states(net, x[None]).values.item())
    request = confidence <= limit or force
    info = dict(initial_score=confidence, requested=request, review_required=True)
    if request:
        if bottom is None:
            return None, dict(
                info,
                status="ask",
                reason="Supply a registered underside depth view or review the channel counts manually.",
            )
        check(
            np.ndim(bottom["pitch_mm"]) == 0
            and np.isclose(bottom["pitch_mm"], arrays["pitch_mm"], rtol=1e-5, atol=0),
            "camera pitch mismatch",
        )
        x = v.data.registered(x, arrays, bottom["depth_mm"], bottom["mask"])
        info["measured_channels_and_through"] = v.data.counts(x)
    return torch.from_numpy(x)[None], info


@torch.inference_mode()
def generate(model, arrays, output, bottom=None, force=False, instruction=None, step=False):
    (net, t, h), limit = model
    x, info = select(net, limit, arrays, bottom, force)
    if x is None:
        return info
    words = q.m.tokens(instruction) if instruction is not None else None
    record = q.j.reconstruct(
        net, arrays, output, step, features_fn=lambda _: x, origin="view38_estimate"
    )
    result = dict(info, status="draft", recipe=record["recipe"])
    if words is not None:
        if info["requested"] and v.data.counts(x[0].numpy()) != (
            record["recipe"]["channels"],
            record["recipe"]["through"],
        ):
            result["edit"] = dict(
                status="ask",
                reason="Draft and measured opening counts disagree. Review the source.",
            )
        elif 1 in words:
            result["edit"] = dict(status="ask", reason="unknown wording")
        else:
            logits = net(x, torch.tensor([words]))[0][0]
            result["edit"] = q.j.decide(logits, record["recipe"], t, h)
    result["artifacts"] = artifacts(output)
    q.tools34.save(output / "review.json", result)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "observations", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--bottom", type=Path)
    p.add_argument("--force-view", action="store_true")
    p.add_argument("--instruction")
    p.add_argument("--step", action="store_true")
    a = p.parse_args()
    with np.load(a.observations, allow_pickle=False) as arrays:
        bottom = None
        if a.bottom:
            with np.load(a.bottom, allow_pickle=False) as z:
                bottom = {k: z[k] for k in ("depth_mm", "mask", "pitch_mm")}
        print(
            json.dumps(
                generate(
                    v.load(a.weights), arrays, a.output, bottom, a.force_view, a.instruction, a.step
                )
            )
        )
