"""Reproducible synthetic requests for relative hole placement."""

import argparse
import hashlib
import itertools
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F
from .fixtures import write_json, write_rows
from .relative import CHOICES, FIELDS, Network, parse


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


NAMES = {
    "none": ["One through hole", "A single hole", "Drill one round opening"],
    "x": [
        "Two holes mirrored left and right",
        "Mirror the hole across the Y axis",
        "A pair reflected left to right",
    ],
    "y": [
        "Two holes mirrored top and bottom",
        "Mirror the hole across the X axis",
        "A pair reflected top to bottom",
    ],
    "both": [
        "Four mirrored holes",
        "Reflect the hole across both axes",
        "Four holes symmetric left to right and top to bottom",
    ],
}
FRESH = {
    "none": "Just one drilled opening",
    "x": "Duplicate the opening by reversing X only",
    "y": "Duplicate the opening by reversing Y only",
    "both": "Reflect across horizontal and vertical centerlines to get four holes",
}


def render(rng, split, i):
    k = {name: rng.choice(options) for name, options in CHOICES.items()}
    if split in ("order", "wording"):
        k = dict(zip(CHOICES, list(itertools.product(*CHOICES.values()))[i % 36], strict=True))
    p = dict(
        width=rng.randint(90, 160),
        depth=rng.randint(78, 120),
        thickness=rng.randint(6, 18),
        diameter=rng.randint(4, 10),
    )
    for a in "xy":
        p[a] = rng.randint(12, 26) * (rng.choice([1, -1]) if k[a + "_from"] == "center" else 1)
    novel = split == "wording"

    def field(name):
        n = p[name]
        size = f"{n} mm" if rng.random() > 0.25 else f"{n / 10:g} cm"
        if name in "xy":
            edge = k[name + "_from"]
            if edge == "center":
                if novel:
                    return f"center based {name} coordinate {size}"
                return rng.choice(
                    [
                        f"{name} offset {size} from center",
                        f"{size} on {name} from the center",
                        f"centered coordinates {name} {size}",
                    ]
                )
            if novel:
                return f"leave {size} between the {edge} side and the hole center"
            return rng.choice(
                [
                    f"{size} from the {edge} edge",
                    f"{edge} edge distance {size}",
                    f"offset {size} inward from {edge}",
                    f"{edge} inset of {size}",
                ]
            )
        alt = dict(width="wide", depth="deep", thickness="thick", diameter="in diameter")[name]
        if novel:
            return f"the {name} should measure {size}"
        return rng.choice([f"{name} {size}", f"{size} {alt}", f"{name} of {size}"])

    phrase = FRESH[k["mirror"]] if novel else rng.choice(NAMES[k["mirror"]])
    order = []
    sentences = []
    for prefix, fields in [
        (rng.choice(["Plate", "Rectangular plate", "Start with a plate"]), FIELDS[:3]),
        (phrase, FIELDS[3:]),
    ]:
        orders = list(itertools.permutations(fields))
        eligible = orders[4:] if split == "order" else orders[:4]
        group = rng.choice(eligible)
        order.extend(group)
        sentences.append(prefix + " " + ", ".join(field(f) for f in group))
    if rng.random() < 0.3:
        order = order[3:] + order[:3]
        sentences.reverse()
    prompt = ". ".join(sentences) + "."
    words, values = parse(prompt)
    if [n for _, n in values] != [p[f] for f in order]:
        raise ValueError("render mismatch")
    edit = {"width": p["width"] + 14, "depth": p["depth"] + 8}
    return dict(
        id=f"{split}{i:04}",
        split=split,
        prompt=prompt,
        words=words,
        bindings=order,
        request=dict(parameters=p, pattern=k, edits=[edit]),
    )


def data():
    rng = random.Random(251)
    seen = set()
    for split, n in [("train", 3200), ("validation", 320), ("order", 36), ("wording", 36)]:
        for i in range(n):
            while True:
                row = render(rng, split, i)
                key = tuple(row["words"])
                if key not in seen:
                    break
            seen.add(key)
            yield row


def train(out, examples=None):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(251)
    torch.set_num_threads(2)
    rng = random.Random(251)
    all_rows = list(data() if examples is None else examples)
    training = [r for r in all_rows if r["split"] in ("train", "validation")]
    write_rows(out / "examples.jsonl", training)
    write_rows(out / "trials.jsonl", [r for r in all_rows if r["split"] in ("order", "wording")])
    vocab = {"@": 2}
    for w in sorted({w for r in training if r["split"] == "train" for w in r["words"]} - {"@"}):
        vocab[w] = len(vocab) + 2
    groups = {k: [] for k in ("train", "validation")}
    for r in training:
        groups[r["split"]].append(
            (
                [vocab.get(w, 1) for w in r["words"]],
                [v.index(r["request"]["pattern"][k]) for k, v in CHOICES.items()],
                [FIELDS.index(a) for a in r["bindings"]],
            )
        )
    model = Network(len(vocab) + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    start = time.monotonic()
    history = []
    best = float("inf")
    for epoch in range(16):
        losses = {}
        for split, items in groups.items():
            fit = split == "train"
            model.train(fit)
            total = 0
            if fit:
                rng.shuffle(items)
            with torch.set_grad_enabled(fit):
                for i in range(0, len(items), 96):
                    x, y, z = zip(*items[i : i + 96])
                    n = max(map(len, x))
                    heads, roles = model(torch.tensor([a + [0] * (n - len(a)) for a in x]))
                    loss = sum(
                        F.cross_entropy(h, t) for h, t in zip(heads, torch.tensor(y).T, strict=True)
                    ) + F.cross_entropy(roles.transpose(1, 2), torch.tensor(z))
                    if fit:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    total += float(loss.detach()) * len(x)
            losses[split] = total / len(items)
        history.append(losses)
        print(epoch + 1, losses, flush=True)
        if losses["validation"] < best:
            best = losses["validation"]
            torch.save(
                dict(
                    choices=CHOICES,
                    fields=FIELDS,
                    vocab=vocab,
                    weights=model.state_dict(),
                    epoch=epoch + 1,
                ),
                out / "relative.pt",
            )
    write_json(
        out / "training.json",
        dict(
            parameters=sum(p.numel() for p in model.parameters()),
            seed=251,
            threads=2,
            seconds=time.monotonic() - start,
            history=history,
            selected_epoch=min(range(16), key=lambda i: history[i]["validation"]) + 1,
            hashes={f: digest(out / f) for f in ("relative.pt", "examples.jsonl", "trials.jsonl")},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/relative"))
    train(p.parse_args().output)
