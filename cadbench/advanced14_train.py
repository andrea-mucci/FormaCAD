"""Train operation and placement predictions from generated phrase assignments."""

import argparse
from pathlib import Path
from random import Random
import torch
from torch.nn.functional import cross_entropy
from . import advanced14 as a

from .advanced14_words import NAMES, WORDS

SEED = 1403
COUNT = 4800


def training():
    r = Random(SEED)
    for i in range(COUNT):
        kind = a.KINDS[i % len(a.KINDS)]
        verbs = ["use a ", "add a ", "make a ", "place a ", ""]
        if kind not in ("boss", "bored_boss", "recessed_boss"):
            verbs.append("cut a ")
        if kind in ("hole", "counterbore", "countersink"):
            verbs.append("drill a ")
        title = r.choice(verbs) + r.choice(NAMES[kind])
        fields = [(title, kind)]
        labels = [
            r.choice(["x", "left", "right"]),
            r.choice(["y", "bottom", "top"]),
            *a.GEOMETRY_SIZES[kind],
        ]
        for axis in "xy":
            if r.random() < 0.5:
                labels.extend(["pitch_" + axis, "count_" + axis])
        for k in labels:
            choices = WORDS[k]
            if k == "diameter" and kind in ("counterbore", "countersink"):
                choices = choices + ["pilot", "pilot diameter"]
            word = r.choice(choices)
            value = (
                str(r.randint(2, 4))
                if k.startswith("count_")
                else str(r.randint(1, 70)) + r.choice(["", " mm"])
            )
            phrase = r.choice(
                [
                    f"{word} {value}",
                    f"{value} {word}",
                    f"the {word} is {value}",
                    f"{word} of {value}",
                ]
            )
            fields.append((phrase, k))
        r.shuffle(fields)
        yield ", ".join(t for t, _ in fields), [k for _, k in fields]


def train(path, epochs=6):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rows = [(a.phrases(line), labels) for line, labels in training()]
    vocab = {
        t: i + 1
        for i, t in enumerate(
            sorted({w for groups, _ in rows for words, _ in groups for w in words})
        )
    }
    x = torch.stack([a.encode(groups, vocab) for groups, _ in rows])
    y = torch.full((len(rows), a.MAX_FIELDS, 2), -100, dtype=torch.long)
    for i, (_, labels) in enumerate(rows):
        for j, k in enumerate(labels):
            if k in a.KINDS:
                y[i, j, 0] = a.KINDS.index(k)
            else:
                y[i, j, 1] = a.ROLES.index(k)
    model = a.Net(len(vocab) + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch in range(epochs):
        for idx in torch.randperm(len(rows)).split(64):
            outputs = model(x[idx])
            loss = sum(
                cross_entropy(logits.transpose(1, 2), y[idx, :, i])
                for i, logits in enumerate(outputs)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(epoch + 1, float(loss.detach()), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(schema="advanced14.v1", model=model.state_dict(), vocab=vocab), path)
    print(sum(p.numel() for p in model.parameters()), "parameters")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    train(p.parse_args().output)
