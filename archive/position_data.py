"""Seeded placement clauses with explicit role labels and held-out text and field orders."""

from decimal import Decimal
import hashlib
import itertools
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .fixtures import write_json, write_rows
from .position import FIELDS, KINDS, ROLES, Network, parse

NAMES = {
    "plate": ["plate", "rectangular base", "flat plate", "rectangular stock"],
    "hole": ["hole", "round through hole", "through bore", "circular opening"],
    "slot_x": ["horizontal slot", "slot along X", "horizontal through slot", "X oriented slot"],
    "slot_y": ["vertical slot", "slot along Y", "vertical through slot", "Y oriented slot"],
}
FRESH = {
    "plate": "rectangular blank",
    "hole": "bored opening",
    "slot_x": "opening elongated horizontally",
    "slot_y": "opening elongated vertically",
}
WORDS = {
    "width": ["width", "wide"],
    "depth": ["depth", "deep"],
    "thickness": ["thickness", "thick"],
    "diameter": ["diameter", "across"],
    "length": ["length", "long"],
    "x": ["X", "on X"],
    "y": ["Y", "on Y"],
}


def render(rng, kind, values, split):
    orders = list(itertools.permutations(FIELDS[kind]))
    withheld = orders[::4]
    fields = rng.choice(withheld if split == "order" else [o for o in orders if o not in withheld])
    parts = []
    for f in fields:
        value = Decimal(str(values[f]))
        cm = rng.random() < 0.2
        size = (
            format(value / 10 if cm else value, "f")
            + rng.choice(["", " "])
            + ("cm" if cm else "mm")
        )
        if value > 0 and f in ("x", "y") and rng.random() < 0.5:
            size = "+" + size
        noun, adj = WORDS[f]
        if split == "wording":
            phrase = (
                f"{noun} specified as {size}"
                if f not in ("x", "y")
                else f"coordinate {noun} equals {size}"
            )
        else:
            phrase = rng.choice(
                [f"{noun} {size}", f"{noun} of {size}", f"{size} {adj}", f"{noun}={size}"]
            )
        parts.append(phrase)
    if split == "wording":
        text = f"For the {FRESH[kind]} use " + ", then ".join(parts)
    else:
        name = rng.choice(NAMES[kind])
        lead = rng.choice(["", "Make a ", "Use a ", "I need a "])
        text = lead + name + rng.choice([": ", " ", " with "]) + ", ".join(parts)
    words, measures = parse(text + ". Plate width 100 mm depth 80 mm thickness 5 mm")[0]
    if [v for _, v in measures] != [values[f] for f in fields]:
        raise ValueError("measurement drift")
    return dict(text=text, words=words, kind=kind, fields=list(fields))


def values(rng, kind, index=0):
    if kind == "plate":
        return dict(
            width=rng.randint(125, 155), depth=rng.randint(85, 114), thickness=rng.randint(5, 15)
        )
    x = (-1 if index == 0 else 1) * rng.randint(19, 36)
    y = rng.randint(-20, 20)
    if index == 2:
        x, y = 0, rng.randint(-13, 13)
    return dict(
        x=x,
        y=y,
        **(
            dict(diameter=rng.randint(4, 10))
            if kind == "hole"
            else dict(length=rng.randint(14, 21), width=rng.randint(4, 8))
        ),
    )


def clauses():
    rng = random.Random(841)
    seen = set()
    for split, count in [("train", 2400), ("validation", 240)]:
        for i in range(count):
            kind = KINDS[i % 4]
            while True:
                r = render(rng, kind, values(rng, kind, rng.randrange(2)), split)
                key = tuple(r["words"])
                if key not in seen:
                    break
            seen.add(key)
            yield dict(split=split, **r)


def trials():
    rng = random.Random(930)
    seen = set()
    for split in ("order", "wording"):
        for i in range(60):
            params = values(rng, "plate")
            ops = [("plate", params.copy())] + [
                (k, values(rng, k, j)) for j, k in enumerate(rng.choices(KINDS[1:], k=2))
            ]
            # Randomly reverse opening encounter order so sign is independent of feature index.
            if i % 2:
                ops[1:] = reversed(ops[1:])
            ops.insert(rng.randrange(3), ops.pop(0))
            phrases = []
            openings = []
            bindings = []
            for kind, v in ops:
                row = render(rng, kind, v, split)
                phrases.append(row["text"])
                if kind == "plate":
                    prefix = ""
                else:
                    prefix = f"f{len(openings) + 1}_"
                    openings.append(dict(kind=kind, **{f: prefix + f for f in v}))
                    params.update({prefix + f: x for f, x in v.items()})
                bindings.extend(prefix + f for f in row["fields"])
            text = ". ".join(phrases) + "."
            key = tuple(tuple(w) for w, m in parse(text))
            if key in seen:
                raise ValueError("duplicate normalized prompt")
            seen.add(key)
            edit = f"f{1 + i % 2}_" + ("x" if (i // 2) % 2 else "y")
            yield dict(
                id=f"{split}{i:03}",
                split=split,
                prompt=text,
                bindings=bindings,
                request=dict(
                    parameters=params, openings=openings, edits=[{edit: params[edit] + 1.75}]
                ),
            )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(841)
    rng = random.Random(841)
    rows = list(clauses())
    write_rows(out / "clauses.jsonl", rows)
    write_rows(out / "trials.jsonl", list(trials()))
    vocab = {
        w: i + 2
        for i, w in enumerate(
            sorted({w for r in rows if r["split"] == "train" for w in r["words"]})
        )
    }
    model = Network(len(vocab) + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    history = []
    best = float("inf")

    def pack(r):
        labels = iter(r["fields"])
        return (
            [vocab.get(w, 1) for w in r["words"]],
            KINDS.index(r["kind"]),
            [ROLES.index(next(labels)) if w == "@" else -100 for w in r["words"]],
        )

    groups = {s: [pack(r) for r in rows if r["split"] == s] for s in ("train", "validation")}
    start = time.monotonic()
    for epoch in range(1, 17):
        record = dict(epoch=epoch)
        for split, data in groups.items():
            fit = split == "train"
            model.train(fit)
            if fit:
                rng.shuffle(data)
            total = 0
            with torch.set_grad_enabled(fit):
                for i in range(0, len(data), 64):
                    batch = data[i : i + 64]
                    width = max(len(r[0]) for r in batch)

                    def tensor(k, pad):
                        return torch.tensor([r[k] + [pad] * (width - len(r[k])) for r in batch])

                    ids = tensor(0, 0)
                    if fit:
                        ids[(ids > 1) & (ids != vocab["@"]) & (torch.rand(ids.shape) < 0.04)] = 1
                    op, roles = model(ids)
                    loss = F.cross_entropy(
                        op, torch.tensor([r[1] for r in batch])
                    ) + F.cross_entropy(roles.transpose(1, 2), tensor(2, -100))
                    if fit:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    total += float(loss.detach()) * len(batch)
            record[split] = total / len(data)
        history.append(record)
        print(record, flush=True)
        if record["validation"] < best:
            best = record["validation"]
            torch.save(
                dict(schema=1, fields=FIELDS, vocab=vocab, weights=model.state_dict(), epoch=epoch),
                out / "position.pt",
            )
    write_json(
        out / "training.json",
        dict(
            history=history,
            selected_epoch=min(history, key=lambda r: r["validation"])["epoch"],
            seed=841,
            threads=2,
            seconds=time.monotonic() - start,
            parameters=sum(p.numel() for p in model.parameters()),
            torch=str(torch.__version__),
            counts={s: len(d) for s, d in groups.items()},
            hashes={
                name: digest(out / name)
                for name in ("position.pt", "clauses.jsonl", "trials.jsonl")
            },
        ),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/position"))
    train(p.parse_args().output)
