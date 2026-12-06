"""Recover a reviewable fluted draft or edit channels on a verified source."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .joint37 import data, j, load, m, e, tools34
from .organic16_mesh import check


def features(arrays, partial=False):
    return torch.from_numpy(data.observe(arrays, partial))[None]


@torch.inference_mode()
def propose(bundle, arrays, recipe, instruction):
    words = m.tokens(instruction)
    if 1 in words:
        return dict(status="ask", reason="unknown wording", review_required=True)
    net, t, h = bundle
    logits = net(features(arrays), torch.tensor([words]))[0][0]
    return j.decide(logits, recipe, t, h)


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    recover = sub.add_parser("reconstruct")
    recover.add_argument(
        "--partial", action="store_true", help="Use axial cameras and oriented points only"
    )
    edit = sub.add_parser("edit")
    edit.add_argument("--agree-with", type=Path, help="Require a second checkpoint to agree")
    edit.add_argument("--record", type=Path, required=True)
    edit.add_argument("--instruction", required=True)
    for p in (recover, edit):
        for key in ("weights", "observations", "output"):
            p.add_argument("--" + key, type=Path, required=True)
        p.add_argument("--step", action="store_true")
    args = parser.parse_args()
    bundle = load(args.weights)
    with np.load(args.observations, allow_pickle=False) as arrays:
        if args.mode == "reconstruct":
            result = j.reconstruct(
                bundle[0],
                arrays,
                args.output,
                args.step,
                features_fn=lambda a: features(a, args.partial),
                origin="joint37_estimate",
            )
        else:
            bundles = [bundle]
            if args.agree_with:
                check(
                    tools34.digest(args.weights) != tools34.digest(args.agree_with),
                    "duplicate model",
                )
                bundles.append(load(args.agree_with))

            def vote(src, r):
                replies = [propose(model, src, r, args.instruction) for model in bundles]
                return e.agree(replies) if len(replies) > 1 else replies[0]

            result = m.validated_edit(
                json.loads(args.record.read_text()),
                arrays,
                args.output,
                args.step,
                vote,
            )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
