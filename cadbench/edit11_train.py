"""Fit a contextual instruction reader from synthetic edit plans."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import torch
from torch.nn import functional as F

from . import edit11 as m

SEED = 11041
TEMPLATES = {
    "set": [
        "set @ to #",
        "make @ #",
        "actually # for @",
        "could @ be #",
        "put @ at #",
        "i meant # for @",
        "bring @ down to #",
        "i want @ at #",
        "use # on @",
        "change @ to # instead",
        "give @ a value of #",
        "i would prefer # for @",
        "@ should be #",
        "can @ come up to #",
        "make @ equal #",
        "i would like @ to be #",
        "adjust @ to #",
        "switch @ to #",
        "i need # on @",
        "can we have @ at #",
        "use # for @",
        "get @ down to #",
        "move @ to #",
        "could you make @ # instead",
    ],
    "increase": [
        "increase @ by #",
        "add # to @",
        "add another # to @",
        "make @ # bigger",
        "grow @ by #",
        "raise @ #",
        "@ needs # more",
        "bump @ up by #",
        "can @ go up by #",
        "another # on @",
        "@ needs another #",
        "i want @ # higher",
        "enlarge @ by #",
        "make @ taller by #",
        "give @ an extra #",
        "could we add # on @",
        "@ should be # longer",
        "go up # on @",
        "increase @ #",
        "@ # wider",
        "move @ up #",
        "shift @ right #",
    ],
    "decrease": [
        "decrease @ by #",
        "reduce @ #",
        "take # off @",
        "make @ # smaller",
        "shrink @ by #",
        "lower @ #",
        "@ needs # less",
        "bring @ down by #",
        "can @ go down by #",
        "shave # off @",
        "trim @ by #",
        "i want @ # lower",
        "make @ shorter by #",
        "drop @ by #",
        "@ should be # narrower",
        "go down # on @",
        "decrease @ #",
        "move @ down #",
        "shift @ left #",
    ],
    "reject": [
        "is @ #",
        "do not change @ to #",
        "should @ be # or more",
        "maybe # on @",
        "if @ is #",
        "is # enough for @",
        "never set @ to #",
        "can you check @ at #",
        "is @ still #",
        "what if @ were #",
        "measure @ at #",
        "is @ more than #",
        "read @ as # or less",
    ],
}
PREFIX = [
    "",
    "",
    "",
    "please",
    "can we",
    "could you",
    "actually",
    "now",
    "i would like to",
    "for this edit",
    "kindly",
    "go ahead and",
]
SUFFIX = ["", "", "", "please", "instead", "thanks", "now"]
REFERENCES = {
    "last": [
        "it",
        "that",
        "this",
        "that dimension",
        "this measurement",
        "the last item",
        "the same dimension",
        "that same item",
        "the current value",
        "the latest dimension",
        "the last edited field",
    ],
    "earlier": [
        "the earlier item",
        "the previous item",
        "the earlier dimension",
        "the previous measurement",
        "the value before that",
        "the item before that",
        "the field before this",
        "the previous dimension",
        "the earlier value",
        "the previous field",
    ],
}


def sample(rng):
    memory = [rng.choice(m.FIELDS) for _ in range(2)]
    slot = rng.choice(m.SLOTS)
    action = rng.choices(m.ACTIONS, [4, 3, 3, 1])[0]
    field = rng.choice(m.FIELDS)
    template = rng.choice(TEMPLATES[action])
    if slot in m.SLOTS[:2] and rng.random() < 0.52:
        field = memory[m.SLOTS.index(slot)]
        target = rng.choice(REFERENCES[slot])
    elif slot == "last":
        target = rng.choice(
            [
                "its $",
                "this feature $",
                "the $ of that item",
                "$ on the same feature",
                "the current $",
                "the latest $",
                "the $ of this item",
                "that same feature $",
                "$ of it",
                "$ on that item",
            ]
        ).replace("$", field)
    elif slot == "earlier":
        target = rng.choice(
            [
                "the previous $",
                "the earlier feature $",
                "the $ on the previous feature",
                "the $ of the earlier item",
                "$ of the previous item",
                "the $ of the previous feature",
                "the earlier $",
            ]
        ).replace("$", field)
    elif slot == "named":
        target = rng.choice(
            [
                "the <owner> $",
                "<owner> $",
                "the $ of the <owner>",
                "$ on <owner>",
                "that <owner> $",
                "the $ for <owner>",
            ]
        ).replace("$", field)
    else:
        target = rng.choice(["the ", ""]) + field
    if action != "reject" and rng.random() < 0.14:
        if slot == "named" and field in ("width", "height", "length", "diameter", "thickness"):
            adjective = {
                "width": "wide",
                "height": "high",
                "length": "long",
                "diameter": "across",
                "thickness": "thick",
            }[field]
            template = rng.choice(
                [
                    "make <owner> # " + adjective,
                    "give the <owner> a " + field + " of #",
                    "i want <owner> # " + adjective,
                ]
            )
            action = "set"
        elif slot in ("last", "named"):
            target = "it" if slot == "last" else "the <owner>"
            direction = rng.choice(list(m.DIRECTIONS))
            field = m.DIRECTIONS[direction]
            action = "increase" if direction in ("right", "up") else "decrease"
            template = rng.choice(
                ["move @ $ #", "shift @ $ by #", "slide @ # $", "push @ # to the $", "move @ # $"]
            ).replace("$", direction)
            if slot == "last":
                memory[0] = field
    body = template.replace("@", target).replace("#", "<value>")
    words = " ".join([rng.choice(PREFIX), body, rng.choice(SUFFIX)]).split()
    if slot != "earlier" and rng.random() < 0.45:
        memory[1] = "none"
    if slot not in m.SLOTS[:2] and rng.random() < 0.35:
        memory = ["none", "none"]
    return m.sequence(memory, words), [
        m.ACTIONS.index(action),
        m.SLOTS.index(slot),
        m.FIELDS.index(field),
    ]


def rows(seed, n):
    rng = random.Random(seed)
    return [sample(rng) for _ in range(n)]


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def train(path, n=12000, epochs=9):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    examples = rows(SEED, n)
    counts = Counter(t for words, _ in examples for t in words)
    vocab = {t: i for i, t in enumerate(["<pad>", "<unknown>", *sorted(counts)])}
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([vocab[t] for t in words]) for words, _ in examples], batch_first=True
    )
    y = torch.tensor([label for _, label in examples])
    model = m.Reader(len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025)
    losses = []
    print(sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    for epoch in range(epochs):
        total = 0
        for idx in torch.randperm(n).split(96):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx])
            loss = sum(F.cross_entropy(z, y[idx, i]) for i, z in enumerate(logits))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)
        losses.append(round(total / n, 6))
        print(epoch + 1, losses[-1], flush=True)
    with path.open("xb") as stream:
        torch.save(
            dict(
                state=model.state_dict(),
                vocab=vocab,
                n=n,
                seed=SEED,
                losses=losses,
                training_sha256=fingerprint(examples),
            ),
            stream,
        )
    m.load.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    train(p.parse_args().output)
