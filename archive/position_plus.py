"""Wider language supervision for the same signed placement parser."""

import argparse
import itertools
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .fixtures import write_json, write_rows
from . import position
from .position import FIELDS, KINDS, ROLES, Network, ROOT, parse
from .position_data import clauses, values, digest

WEIGHTS = ROOT / "weights/position-plus.pt"
RESULTS = ROOT / "results/position-plus"


def load(path=WEIGHTS):
    return position.load(path)


NAMES = {
    "plate": [
        "plate",
        "rectangular plate",
        "base",
        "rectangular base plate",
        "stock",
        "rectangular stock",
        "blank",
        "flat blank",
        "sheet",
        "panel",
        "rectangular slab",
        "block",
        "body",
        "substrate",
    ],
    "hole": [
        "hole",
        "round through hole",
        "bore",
        "through bore",
        "bored hole",
        "circular cutout",
        "round opening",
        "through opening",
        "clearance hole",
        "drilled opening",
        "circular bore",
        "drilling",
        "round cut",
    ],
}
for axis, orientation, adverb in [
    ("X", "horizontal", "horizontally"),
    ("Y", "vertical", "vertically"),
]:
    NAMES["slot_" + axis.lower()] = [
        f"{orientation} slot",
        f"{orientation} oblong opening",
        f"slot oriented {adverb}",
        f"{adverb} elongated slot",
        f"slot running {adverb}",
        f"cutout stretched {adverb}",
        f"slot parallel to {axis}",
        f"slot aligned with the {axis} axis",
        f"slot along {axis}",
        f"{axis} slot",
        f"{axis} oriented oblong",
        f"rounded slot long axis {axis}",
        f"opening with its long side {orientation}",
        f"slotted cut {orientation}",
        f"elongated {orientation} opening",
        f"{adverb} oriented opening",
        f"{orientation} racetrack slot",
        f"obround running along {axis}",
        f"capsule cut along {axis}",
    ]
NOUN = {
    "width": ["width", "overall width", "breadth", "width", "width"],
    "depth": [
        "depth",
        "overall depth",
        "depth",
        "depth",
        "front to back span",
        "Y span",
        "Y dimension",
        "length in Y",
        "height in plan",
    ],
    "thickness": [
        "thickness",
        "stock thickness",
        "material thickness",
        "gauge",
        "Z dimension",
        "height",
        "thickness",
    ],
    "diameter": [
        "diameter",
        "diameter",
        "through diameter",
        "bore diameter",
        "diam",
        "size",
        "dia",
        "hole size",
    ],
    "length": [
        "length",
        "overall length",
        "total length",
        "end to end length",
        "full length",
        "length",
        "major dimension",
        "long dimension",
    ],
    "x": [
        "X",
        "X",
        "X coordinate",
        "X position",
        "horizontal position",
        "center X",
        "centre X",
        "X offset",
        "X location",
        "abscissa",
        "position on X",
        "horizontal coordinate",
        "X center",
        "X centre",
    ],
    "y": [
        "Y",
        "Y",
        "Y coordinate",
        "Y position",
        "vertical position",
        "center Y",
        "centre Y",
        "Y offset",
        "Y location",
        "ordinate",
        "position on Y",
        "vertical coordinate",
        "Y center",
        "Y centre",
    ],
}
AFTER = {
    "width": ["wide", "in width", "width", "across"],
    "depth": ["deep", "in depth", "front to back", "depth"],
    "thickness": ["thick", "in thickness", "thickness", "high"],
    "diameter": ["diameter", "in diameter", "across", "dia"],
    "length": ["long", "end to end", "in length", "overall length"],
    "x": ["on X", "along X", "in X", "X", "for X", "in the X direction"],
    "y": ["on Y", "along Y", "in Y", "Y", "for Y", "in the Y direction"],
}


def varied(rng, kind):
    pick = rng.choice
    opts = list(itertools.permutations(FIELDS[kind]))
    order = pick([o for o in opts if o not in opts[::4]])
    dims = values(rng, kind, rng.randrange(2))
    phrases = []
    for role in order:
        value = dims[role]
        size = f"{value / 10:g} cm" if rng.random() < 0.2 else f"{value} mm"
        if role in ("x", "y") and value > 0 and rng.random() < 0.45:
            size = "+" + size
        nouns = NOUN[role]
        if role == "width":
            nouns = nouns + (
                ["X span", "X dimension", "length in X"]
                if kind == "plate"
                else ["minor dimension", "short dimension", "slot diameter"]
            )
        if rng.random() < 0.34:
            phrases.append(size + " " + pick(AFTER[role]))
        else:
            prefix = pick(["", "the ", "set the ", "use ", "with ", "its ", "make the ", ""])
            link = pick(
                [
                    " ",
                    " ",
                    " is ",
                    " of ",
                    " equals ",
                    " at ",
                    " set to ",
                    " should be ",
                    " measures ",
                    " = ",
                    " to ",
                    " given as ",
                    " fixed at ",
                    " is set at ",
                    " comes to ",
                    " specified at ",
                    " is ",
                ]
            )
            phrases.append(prefix + pick(nouns) + link + size)
    feature = pick(NAMES[kind])
    if rng.random() < 0.24:
        phrases.insert(
            rng.randint(1, len(phrases)),
            pick(["for the ", "in the ", "on the ", "this is the "]) + feature,
        )
    else:
        phrases.insert(
            0,
            pick(
                [
                    "Make a ",
                    "The ",
                    "Please add a ",
                    "Use a ",
                    "Design a ",
                    "I need a ",
                    "Start with a ",
                    "For my ",
                    "Create a ",
                    "Cut a " if kind != "plate" else "Prepare a ",
                    "",
                ]
            )
            + feature,
        )
    text = (
        phrases[0] + " " + pick(["", ": ", "with ", "having ", "measuring ", "using "]) + phrases[1]
    )
    for p in phrases[2:]:
        text += pick([", ", ", then ", " and ", ", and ", " "]) + p
    words, nums = parse(text + ". Plate width 100 mm depth 80 mm thickness 5 mm")[0]
    if [v for _, v in nums] != [dims[f] for f in order]:
        raise ValueError("measurement drift")
    return dict(kind=kind, words=words, fields=list(order), text=text)


def dataset():
    rng = random.Random(177)
    base = list(clauses())
    seen = {tuple(r["words"]) for r in base}
    yield from base
    for split, n in [("train", 6400), ("validation", 640)]:
        for i in range(n):
            while True:
                row = varied(rng, KINDS[i % 4])
                key = tuple(row["words"])
                if key not in seen:
                    break
            seen.add(key)
            yield dict(split=split, **row)


def train(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(841)
    rng = random.Random(841)
    rows = list(dataset())
    write_rows(out / "clauses.jsonl", rows)
    vocab = {
        w: i + 2
        for i, w in enumerate(
            sorted({w for r in rows if r["split"] == "train" for w in r["words"]})
        )
    }
    model = Network(len(vocab) + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    groups = {"train": [], "validation": []}
    for row in rows:
        words = row["words"]
        fields = iter(row["fields"])
        groups[row["split"]].append(
            (
                [vocab.get(w, 1) for w in words],
                KINDS.index(row["kind"]),
                [ROLES.index(next(fields)) if w == "@" else -100 for w in words],
            )
        )
    history = []
    best = float("inf")
    start = time.monotonic()
    for epoch in range(1, 15):
        rec = dict(epoch=epoch)
        for split, group in groups.items():
            fit = split == "train"
            model.train(fit)
            if fit:
                rng.shuffle(group)
            total = 0.0
            with torch.set_grad_enabled(fit):
                for j in range(0, len(group), 128):
                    batch = group[j : j + 128]
                    n = max(len(r[0]) for r in batch)
                    ids = torch.tensor([x + [0] * (n - len(x)) for x, _, _ in batch])
                    if fit:
                        ids[(ids > 1) & (ids != vocab["@"]) & (torch.rand(ids.shape) < 0.045)] = 1
                    labels = torch.tensor([x + [-100] * (n - len(x)) for _, _, x in batch])
                    a, b = model(ids)
                    loss = F.cross_entropy(
                        a, torch.tensor([k for _, k, _ in batch])
                    ) + F.cross_entropy(b.transpose(1, 2), labels)
                    if fit:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    total += float(loss.detach()) * len(batch)
            rec[split] = total / len(group)
        history.append(rec)
        print(rec, flush=True)
        if rec["validation"] < best:
            best = rec["validation"]
            torch.save(
                dict(schema=1, fields=FIELDS, vocab=vocab, weights=model.state_dict(), epoch=epoch),
                out / "position-plus.pt",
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
            counts={k: len(v) for k, v in groups.items()},
            weights=digest(out / "position-plus.pt"),
            clauses=digest(out / "clauses.jsonl"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/position-plus"))
    train(p.parse_args().output)
