"""Isolate owner and source selection given correct operation anchors on unseen synthetic rows."""

from collections import Counter
import json
from random import Random

import torch

from . import bench9, human7_intake, model9 as m, model9_train, study9


def holdout(vocab, n=512):
    rng = Random(99017)
    inputs, graphs = set(), set()

    def remember(row):
        words, _ = m.encode_row(row)
        ids = tuple(vocab.get(t, 1) for t in words)
        graph = human7_intake.graph_key(row["request"])
        fresh = ids not in inputs and graph not in graphs
        inputs.add(ids)
        graphs.add(graph)
        return fresh

    for row in model9_train.public_rows():
        remember(row)
    for _ in range(20 * n):
        row = model9_train.render(rng)
        if remember(row):
            yield row
            n -= 1
            if not n:
                return
    raise ValueError("Could not fill disjoint diagnostic set")


@torch.inference_mode()
def measure(rows, net, vocab):
    totals = Counter()

    def add(key, ok):
        totals[key] += 1
        totals[key + "_correct"] += int(ok)

    for row in rows:
        words, labels = m.encode_row(row)
        x = torch.tensor([[vocab.get(t, 1) for t in words]])
        tags = torch.tensor([[v[0] for v in labels]])
        pos = [i for i, v in enumerate(labels) if m.TAGS[v[0]].startswith("op:")]
        ops = [m.TAGS[labels[i][0]][3:] for i in pos]
        if net is not None:
            _, owners, signs, sources = net(x, tags)
        for i, (tag, owner, sign, source) in enumerate(labels):
            if owner <= 0:
                continue
            field = m.TAGS[tag]
            # Proximity baseline assigns the nearest compatible feature, then
            # the most recent compatible predecessor of the *true* owner.
            predicted = (
                min(
                    (j for j in range(1, len(ops)) if field in m.w.FIELDS[ops[j]]),
                    key=lambda j: abs(pos[j] - i),
                )
                if net is None
                else int(owners[0, i].argmax())
            )
            add("owner", predicted == owner)
            if any(p < i for p in pos[owner + 1 :]):
                add("late_owner", predicted == owner)
            if source < 0:
                continue
            choices = [j for j in range(1, owner) if field in m.w.FIELDS[ops[j]]]
            selected = choices[-1] if net is None else int(sources[0, i].argmax())
            add("source", selected == source)
            if len(choices) > 1:
                add("multiple_sources", selected == source)
            if net is not None:
                add(
                    "signed_link",
                    selected == source and predicted == owner and int(signs[0, i].argmax()) == sign,
                )
    return totals


def run():
    torch.set_num_threads(1)
    net, vocab = m.load()
    rows = list(holdout(vocab))
    variants = dict(
        nearest=None,
        full=net,
        without_content=study9.ablate(net, "content"),
        without_proximity=study9.ablate(net, "proximity"),
    )
    return dict(
        n=len(rows),
        inputs_sha256=bench9.base.b.fingerprint(rows),
        weights_sha256=bench9.base.b.digest(m.WEIGHTS),
        scores={k: measure(rows, v, vocab) for k, v in variants.items()},
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
