"""Train operation pointers with conversational descriptions and delayed instructions."""

import argparse
from itertools import islice
from pathlib import Path
from random import Random
import re

import torch
from torch.nn.functional import cross_entropy

from . import model8_train, model9 as m, whole7 as w
from .whole7_train import save_atomic


def render(r):
    ops = ["plate", *r.choices(m.OPS[1:], k=r.choice([2, 3, 3]))]
    args = []
    late = []

    def mark(k, t):
        return f"[{k}:{t}]"

    def name(i):
        opts = [f"feature {i}", "the " + ["", "first", "second", "third"][i]]
        noun = m.NOUN[m.OPS.index(ops[i])]
        if ops.count(ops[i]) == 1:
            opts.extend(["the " + noun, noun])
        else:
            opts.append(opts[1] + " " + noun)
        return r.choice(opts)

    def val(i, k, n):
        args.append(dict(owner=i, field=k, link="copy", value=[str(n), "mm"]))
        return mark(w.name(i, k), str(n))

    a, b, c = [val(0, k, n + r.randint(-2, 2)) for k, n in zip(w.FIELDS["plate"], [146, 78, 10])]
    noun = mark("plate", "plate")
    dims = r.choice([f"{a} x {b} x {c}", f"{a} by {b} by {c}", f"{a} wide {b} deep and {c} thick"])
    parts = [
        r.choice(
            [
                f"{noun} {dims} mm",
                f"I need a {dims} mm {noun}",
                f"Start with a {noun} measuring {dims} mm",
            ]
        )
    ]
    xs = [0, -36, 36, 0]
    if len(ops) == 4 and r.random() < 0.4:
        xs = [0, -36, 0, 36]
    for i, op in enumerate(ops[1:], 1):
        noun = mark("f" + str(i), m.NOUN[m.OPS.index(op)])
        values = {}
        phrases = []
        detailed = r.random() < 0.6
        for k in w.FIELDS[op]:
            key = w.name(i, k)
            label = {"recess": "depth"}.get(k, k)
            js = [j for j in range(1, i) if k in w.FIELDS[ops[j]] and (k != "x" or xs[i] == -xs[j])]
            defer = detailed and r.random() < 0.45
            owner = name(i)
            if detailed and js and r.random() < 0.6:
                j = r.choice(js)
                neg = k == "x" or (k == "y" and r.random() < 0.25)
                args.append(
                    dict(
                        owner=i, field=k, link=("opposite" if neg else "same") + str(j), value=None
                    )
                )
                source = name(j)
                if neg:
                    phrase = mark(
                        key,
                        r.choice(
                            [
                                f"opposite of {source}",
                                f"negative of {source}",
                                f"opposite {source} {label}",
                            ]
                        ),
                    )
                    body = r.choice([f"{label} {phrase}", f"{label} should stay {phrase}"])
                else:
                    phrase = mark(
                        key,
                        r.choice(
                            [
                                f"same as {source}",
                                f"linked to {source}",
                                f"tied to {source}",
                                f"follow {source}",
                                f"match {source} {label}",
                            ]
                        ),
                    )
                    verb = ":follow " in phrase or ":match " in phrase
                    connectors = (
                        ["should", "must", "will"] if verb else ["", "should stay", "stays"]
                    )
                    body = " ".join(filter(None, (label, r.choice(connectors), phrase)))
                    if r.random() < 0.35:
                        lead = f"{owner} " if defer else "its "
                        body = mark(
                            key,
                            r.choice(
                                [
                                    f"link {lead}{label} to {source}",
                                    f"keep {lead}{label} tied to {source}",
                                    f"match {lead}{label} to {source} {label}",
                                ]
                            ),
                        )
                        (late if defer else phrases).append(body)
                        continue
            else:
                n = dict(
                    x=xs[i],
                    y=r.randint(-11, 11),
                    diameter=r.randint(7, 16),
                    length=r.randint(15, 21),
                    width=r.randint(9, 13),
                    height=r.randint(4, 8),
                    recess=r.randint(2, 5),
                )[k]
                v = val(i, k, n)
                values[k] = v
                body = r.choice(
                    [f"{label} {v}", f"{label} is {v}", f"{label} fixed at {v}", f"{label} of {v}"]
                )
            if defer:
                late.append(
                    r.choice(
                        [
                            f"For {owner}, {body}",
                            f"{owner} {body}",
                            f"Set {owner} {body}",
                            f"Going back to {owner}, its {body}",
                        ]
                    )
                )
            else:
                phrases.append(body)
        prefix = r.choice(
            [
                "",
                "Please add a ",
                "I want a ",
                "Put a ",
                "Then make a ",
                "Next, a ",
                "I'd like a ",
                "Give me a ",
                "Cut a " if op != "boss" else "Raise a ",
            ]
        )
        if detailed:
            r.shuffle(phrases)
            body = noun + " " + r.choice([", ", " and ", ". Its ", " "]).join(phrases)
        else:
            x, y = values["x"], values["y"]
            xy = r.choice([f"({x},{y})", f"X {x} Y {y}", f"({x}, {y})"])
            if op == "rectangle":
                a, b = values["length"], values["width"]
                size = r.choice(
                    [f"{a} by {b}", f"{a} x {b}", f"{a} long and {b} wide", f"length {a} width {b}"]
                )
                noun = r.choice(["through ", "rectangular ", ""]) + noun
            else:
                d = values["diameter"]
                size = r.choice([f"diameter {d}", f"{d} across", f"{d} mm diameter", f"Ø{d}"])
                if op == "hole":
                    size = r.choice([size, d, d + " mm"])
                    noun = r.choice(["through ", ""]) + noun
                else:
                    h = values.get("height", values.get("recess"))
                    high = (
                        r.choice([f"height {h}", f"{h} high", f"h{h}"])
                        if op == "boss"
                        else r.choice([f"depth {h}", f"{h} deep", f"dpt {h}"])
                    )
                    size = r.choice(
                        [f"{size} and {high}", f"{high} with a diameter of {d}", f"{size} {high}"]
                    )
            body = r.choice(
                [
                    f"{size} {noun} at {xy}",
                    f"{noun} {size} at {xy}",
                    f"{noun} at {xy}, {size}",
                    f"{noun} {size} @ {xy}",
                    f"{noun} at {xy} that's {size}",
                ]
            )
            if r.random() < 0.3:
                prefix = (
                    r.choice(["At ", "Over at ", "Centered on "])
                    + xy
                    + r.choice([" I want a ", " put a ", " give me a "])
                )
                body = r.choice([f"{size} {noun}", f"{noun}, {size}"])
        parts.append(prefix + body.strip())
    r.shuffle(late)
    raw = r.choice([". ", ", then ", "; ", " and "]).join(parts) + "."
    if late:
        raw += " " + ". ".join(late) + "."
    text = ""
    spans = {}
    start = 0
    for match in re.finditer(r"\[(\w+):([^\]]+)\]", raw):
        key, value = match.groups()
        text += raw[start : match.start()]
        spans[key] = [len(text), len(text) + len(value)]
        text += value
        start = match.end()
    text += raw[start:]
    ts = m.scan(text)
    units = m.units(ts)
    index = {t.start: i for i, t in enumerate(ts)}
    for arg in args:
        key = w.name(arg["owner"], arg["field"])
        span = spans[key]
        if arg["value"]:
            u = ts[units[index[span[0]]]]
            spans[key] = dict(value=span, unit=[u.start, u.end])
        else:
            spans[key] = dict(link=span)
    return dict(
        text=text, request=w.lower(dict(operations=ops, arguments=args))["request"], spans=spans
    )


def ambiguous_owner(row):
    # The earlier renderer sometimes names a repeated operation without
    # distinguishing which occurrence should receive a link.
    ops = [f["kind"] for f in row["request"]["features"]]
    for key in row["request"].get("relations", {}):
        op = ops[int(key[1]) - 1]
        phrase = row["text"][slice(*row["spans"][key]["link"])]
        if ops.count(op) > 1 and phrase.startswith("lock the " + op + " "):
            return True
    return False


def public_rows():
    yield from islice((row for row in model8_train.public_rows() if not ambiguous_owner(row)), 1600)
    r = Random(901)
    for _ in range(4800):
        yield render(r)


def train(path, extra=(), epochs=8, *, architecture=None):
    torch.set_num_threads(3)
    torch.manual_seed(902)
    rows = [m.encode_row(row) for row in public_rows()]
    count = len(rows)
    rows.extend(m.encode_row(row) for row in extra)
    fit(path, rows, count, epochs, architecture)


def fit(path, rows, count, epochs, architecture, *, lr=0.003, device="cpu", batch_size=64):
    vocab = {t: i + 2 for i, t in enumerate(sorted({t for words, _ in rows for t in words}))}
    x = torch.zeros((len(rows), max(len(words) for words, _ in rows)), dtype=torch.long)
    y = torch.full((*x.shape, 4), -100, dtype=torch.long)
    for i, (words, labels) in enumerate(rows):
        x[i, : len(words)] = torch.tensor([vocab[t] for t in words])
        y[i, : len(words)] = torch.tensor(labels)
    net = m.Reader(vocab, **(architecture or {})).to(device)
    print(sum(p.numel() for p in net.parameters()), len(rows), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    history = []
    for epoch in range(epochs):
        losses = []
        lengths = x.ne(0).sum(1)
        batches = (lengths + torch.rand(len(rows)) * 16).argsort().split(batch_size)
        for b in torch.randperm(len(batches)):
            ids = batches[b]
            z = x[ids]
            n = int(z.ne(0).sum(1).max())
            z = z[:, :n]
            target = y[ids, :n]
            z = z.masked_fill((torch.rand(z.shape) < 0.025) & z.ne(0), 1)
            target = target.to(device)
            heads = net(z.to(device), target[:, :, 0])
            loss = sum(
                cross_entropy(head.transpose(1, 2), target[:, :, j])
                for j, head in enumerate(heads)
                if target[:, :, j].ne(-100).any()
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            losses.append(loss.item())
        schedule.step()
        history.append(round(sum(losses) / len(losses), 6))
        print(epoch + 1, history[-1], flush=True)
    save_atomic(
        dict(
            vocab=vocab,
            state=net.cpu().state_dict(),
            loss=history,
            synthetic=count,
            extra=len(rows) - count,
            **({"architecture": architecture} if architecture else {}),
        ),
        Path(path),
    )
    m.load.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    train(p.parse_args().output)
