"""Score abstention when a neural draft conflicts with measured end openings."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import view38 as v, view38_eval as ev

q = v.q


def score(bundle, rows):
    net, t, h = bundle
    logits, actions, truth, drafts = q.base.infer(net, rows, q.TEST)
    counts = dict(conflicts=0, correct=0, wrong=0, asks=0)
    n = len(logits) // len(rows)
    for i, ((x, r), draft) in enumerate(zip(rows, drafts, strict=True)):
        state = (draft["channels"], draft["through"])
        if x[1, 8] and v.data.counts(x) != state:
            counts["conflicts"] += 1
            counts["asks"] += n
            continue
        for j in range(i * n, (i + 1) * n):
            reply = q.j.decide(logits[j], draft, t, h)
            if reply["status"] == "ask":
                counts["asks"] += 1
            elif state == (r["channels"], r["through"]) and reply[
                "predicted_through"
            ] == q.base.truth(actions[j], truth[j]):
                counts["correct"] += 1
            else:
                counts["wrong"] += 1
    return counts


def evaluate(root, models, seeds):
    test = v.data.read(root)["test"]
    x = np.stack([a for a, _ in test["initial"]])
    results = []
    for seed in seeds:
        bundle, limit = v.load(models / f"view-{seed}.pt")
        request = v.states(bundle[0], x).values.numpy() <= limit
        results.append(
            dict(
                seed=seed,
                selective=score(bundle, ev.choose(test, request)),
                extra=score(bundle, test["extra"]),
            )
        )
    return results


if __name__ == "__main__":
    import json

    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    print(json.dumps(evaluate(**vars(p.parse_args()))))
