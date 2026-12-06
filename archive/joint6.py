"""Isolated matched experiment. No checkpoint is exported or loaded by inference."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import feedback6_train as feedback, whole6 as w, whole6_data as language

OUT = w.WEIGHTS.parents[1] / "results/gen6"
SEEDS = (621, 622, 623)
EPOCHS = 12


def render(request, edit):
    """Serialize the edited dimensions into a single known grammar. Keep original values for the numeric channel."""
    p = request["parameters"]
    f = request["features"][0]
    ops = ["plate", f["kind"]]
    words = ["plate"]
    values = {}
    roles = []
    before = {}

    def number(role, key=None, count=None):
        i = len(words)
        value = edit.get(key, p[key]) if key else count
        unit = "mm" if key else None
        before[i] = float(p[key] if key else value)
        values[i] = (str(value), unit)
        roles.append(role)
        words.append("<measure>" if key else "<count>")

    for k in ("width", "depth", "thickness"):
        words.append(k)
        number(k, k)
    words.append(f["kind"])
    for k in ("x", "y", *(("diameter",) if f["kind"] == "hole" else ("length", "width"))):
        words.append(k)
        number("span" if k == "width" else k, f[k])
    words.extend(["repeat", "feature"])
    number("index", count=1)
    if "pitch_x" in p and "pitch_y" in p:
        if len(request["features"]) != 4:
            raise ValueError("Only two-by-two feedback grids are supported")
        ops.append("grid")
        for axis, k in zip("xy", ["columns", "rows"], strict=True):
            number("n" + axis, count=2)
            words.append(k)
        for axis in "xy":
            words.extend([axis, "pitch"])
            number("p" + axis, "pitch_" + axis)
    else:
        axis = "x" if "pitch_x" in p else "y"
        ops.append("line_" + axis)
        words.append(axis)
        number("n", count=len(request["features"]))
        words.extend(["instances", "pitch"])
        number("pitch", "pitch_" + axis)
    if finish := request.get("finish"):
        ops.append(finish["kind"] + "_" + finish["edges"])
        words.extend([finish["kind"], finish["edges"], "edges"])
        number("size", "finish_size")
    if set(edit) - p.keys():
        raise ValueError("Unknown edit")
    return dict(words=words, values=values, before=before, roles=roles, operations=ops)


def batches(rows, vocab):
    x = torch.zeros((len(rows), max(len(r["words"]) for r in rows)), dtype=torch.long)
    v = torch.zeros((*x.shape, 5))
    roles = torch.full_like(x, -100)
    y = torch.full((len(rows), 6), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        x[i, : len(r["words"])] = torch.tensor([vocab[t] for t in r["words"]])
        for (j, (s, u)), role in zip(r["values"].items(), r["roles"], strict=True):
            n = float(s) * {None: 1, "mm": 1, "cm": 10, "in": 25.4}[u]
            old = r.get("before", {}).get(j, n)
            v[i, j] = torch.tensor(
                [n / 50, abs(n) / 50, (n - old) / 20, abs(n - old) / 20, float(n != old)]
            )
            roles[i, j] = w.ROLES.index(role)
        ops = ["start", *r["operations"], "end"]
        y[i, : len(ops)] = torch.tensor([w.OPS.index(k) for k in ops])
    return x, v, roles, y


def corpus(groups, vocab):
    rows = []
    labels = []
    for row, _, ys in groups:
        for trial, label in zip(row["trials"], ys, strict=True):
            rows.append(render(row["request"], trial["edit"]))
            labels.append(label)
    return batches(rows, vocab), torch.tensor(labels, dtype=torch.float32)


class Joint(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = deepcopy(base)
        self.numeric = nn.Linear(5, 40, bias=False)
        nn.init.zeros_(self.numeric.weight)
        self.head = nn.Sequential(nn.Linear(80, 48), nn.ReLU(), nn.Linear(48, 1))

    def encode(self, x, v):
        m = self.base
        h = m.embed(x) + self.numeric(v)
        h = h + m.local(h.transpose(1, 2)).transpose(1, 2)
        return m.encoder(h, src_key_padding_mask=x.eq(0))

    def risk(self, h, x, v):
        pooled = h.masked_fill(x.eq(0).unsqueeze(-1), 0).sum(1) / x.ne(0).sum(1, keepdim=True)
        edited = (h * v[:, :, -1:]).sum(1)
        return self.head(torch.cat([pooled, edited], 1)).squeeze(1)


def fit(base, data, seed, joint):
    torch.manual_seed(seed)
    model = Joint(base).train()
    opt = torch.optim.AdamW(
        [
            dict(params=model.base.parameters(), lr=0.0002),
            dict(params=model.numeric.parameters(), lr=0.003),
            dict(params=model.head.parameters(), lr=0.003),
        ]
    )
    inputs, labels = data
    for _ in range(EPOCHS):
        for ix in torch.randperm(len(labels)).split(32):
            x, v, roles, y = [a[ix] for a in inputs]
            h = model.encode(x, v)
            ops = model.base.decode(h, x.eq(0), y[:, :-1].clamp_min(0))
            loss = F.cross_entropy(ops.transpose(1, 2), y[:, 1:]) + F.cross_entropy(
                model.base.copy(h).transpose(1, 2), roles
            )
            risk = model.risk(h if joint else h.detach(), x, v)
            loss = loss + F.binary_cross_entropy_with_logits(risk, labels[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.inference_mode()
def generation(model, inputs):
    x, v, roles, y = inputs
    h = model.encode(x, v)
    prefix = y[:, :1]
    for _ in range(5):
        next_op = model.base.decode(h, x.eq(0), prefix)[:, -1].argmax(-1, keepdim=True)
        prefix = torch.cat([prefix, next_op], 1)
    ops = ((prefix == y) | (y == -100)).all(1)
    copies = ((model.base.copy(h).argmax(-1) == roles) | (roles == -100)).all(1)
    return dict(
        n=len(x), ops=int(ops.sum()), roles=int(copies.sum()), exact=int((ops & copies).sum())
    )


@torch.inference_mode()
def evaluate(model, grid, frames):
    inputs, labels = grid
    x, v, *_ = inputs
    p = model.risk(model.encode(x, v), x, v).sigmoid()
    positive = labels.bool()
    diff = p[positive, None] - p[~positive]
    auc = ((diff > 0).float() + 0.5 * (diff == 0)).mean()
    return dict(
        grid=generation(model, inputs),
        language=generation(model, frames),
        risk=dict(
            n=len(p),
            failures=int(labels.sum()),
            tp=int(((p >= 0.5) & positive).sum()),
            fp=int(((p >= 0.5) & ~positive).sum()),
            auc=round(float(auc), 6),
            brier=round(float(((p - labels) ** 2).mean()), 6),
        ),
    )


def run():
    torch.set_num_threads(1)
    path = OUT / "feedback6-data.jsonl"
    train, test = feedback.load_data(path)
    base, vocab = w.load()
    lines = corpus(train, vocab)
    grid = corpus(test, vocab)
    frames = batches(list(language.evaluation()), vocab)
    original = Joint(base).eval()
    before = dict(grid=generation(original, grid[0]), language=generation(original, frames))
    results = []
    for seed in SEEDS:
        for joint in (False, True):
            model = fit(base, lines, seed, joint)
            row = dict(seed=seed, joint=joint, **evaluate(model, grid, frames))
            print(row, flush=True)
            results.append(row)
    return dict(
        whole_sha256=sha256(w.WEIGHTS.read_bytes()).hexdigest(),
        feedback_sha256=sha256(path.read_bytes()).hexdigest(),
        epochs=EPOCHS,
        training_edits=len(lines[1]),
        before=before,
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT / "joint6.json")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    report = run()
    if args.verify:
        if json.loads(args.output.read_text()) != report:
            raise ValueError("Different joint experiment results")
    else:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
