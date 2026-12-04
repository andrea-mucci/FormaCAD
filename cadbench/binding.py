"""Learn local feature types, argument roles and shared diameter links from verified recipes."""

import argparse
from itertools import permutations
import json
from pathlib import Path
import random
import re
import time

import torch
from torch import nn
from torch.nn import functional as F

from .fixtures import write_json
from .hybrid import describe
from .hybrid_data import MEASURE, normalize, digest
from .hybrid_eval import read, rows
from .hybrid_geometry import ZONES, compile_graph
from .language import ROOT, RESULTS as PREVIOUS, inspect_prompt, load_policy

RESULTS = ROOT / "results/binding"
WEIGHTS = ROOT / "weights/binding.pt"
FIELDS = dict(
    plate="width depth thickness",
    disk="diameter thickness",
    bore="diameter",
    square="side",
    boss="diameter height",
    pocket="diameter depth",
    xholes="diameter",
    yholes="diameter",
    xposts="diameter height",
    yposts="diameter height",
    corners="diameter",
    studs="diameter height",
)
OPS = list(FIELDS)
ROLES = sorted(set(" ".join(FIELDS.values()).split()))
ZONE = {op: i for i, zone in enumerate(ZONES) for op in zone}
OWNERS = ["direct", "center", "pair"]


def clauses(prompt):
    _, values = normalize(prompt)
    nums = iter(range(len(values)))
    marked = MEASURE.sub(lambda m: " @" + str(next(nums)) + " ", prompt.lower())
    parts = [re.findall(r"@[0-8]|[a-z]+", p) for p in re.split(r"[.;]+", marked)]
    parts = [p for p in parts if p]
    if not 1 <= len(parts) <= 4 or any(len(p) > 120 for p in parts):
        raise ValueError("Use one sentence per feature group.")
    return parts, values


def labels(r):
    # Training only. The generator defines a shared diameter in the earliest recipe region.
    parts, _ = clauses(r["prompt"])
    remaining = {}
    used = set()
    i = 0
    while i < len(r["tokens"]):
        op = r["tokens"][i]
        fields = FIELDS[op].split()
        refs = r["tokens"][i + 1 : i + 1 + len(fields)]
        remaining[op] = {
            ref: role for ref, role in zip(refs, fields, strict=True) if ref not in used
        }
        used.update(refs)
        i += 1 + len(fields)
    out = []
    for words in parts:
        refs = [w for w in words if w.startswith("@")]
        matches = [op for op, d in remaining.items() if set(d) == set(refs)]
        if len(matches) > 1 and not refs:
            zone = 3 if "four" in words or "corners" in words or "combination" in words else 2
            matches = [op for op in matches if ZONE[op] == zone]
        if len(matches) != 1:
            raise ValueError("unmatched training clause " + r["id"])
        op = matches[0]
        direct = remaining.pop(op)
        owner = 0
        if len(direct) < len(FIELDS[op].split()):
            owner = 2 if "axis pair" in " ".join(words) else 1
        out.append(
            (
                words,
                OPS.index(op),
                owner,
                [ROLES.index(direct[w]) if w in direct else -100 for w in words],
            )
        )
    if remaining:
        raise ValueError("missing clause")
    # Prove the local labels reconstruct all original links, including transitive ties.
    inferred = []
    for words, o, k, roles in out:
        inferred.append((OPS[o], k, {ROLES[t]: w for w, t in zip(words, roles) if t >= 0}))
    if assemble(inferred)[0] != r["tokens"]:
        raise ValueError("link drift " + r["id"])
    return out


def assemble(predicted):
    assigned = {}
    tokens = []
    links = []
    for op, owner, direct in sorted(predicted, key=lambda x: ZONE[x[0]]):
        region = ZONE[op]
        if region in assigned:
            raise ValueError("Multiple clauses describe the same region.")
        args = dict(direct)
        if owner:
            if owner >= region or "diameter" not in assigned.get(owner, {}) or "diameter" in args:
                raise ValueError("Unresolved shared diameter.")
            args["diameter"] = assigned[owner]["diameter"]
        fields = FIELDS[op].split()
        if set(args) != set(fields):
            raise ValueError("Missing or extra dimension.")
        assigned[region] = args
        tokens.extend([op, *[args[k] for k in fields]])
        links.extend(
            dict(
                operation=op,
                role=k,
                slot=args[k],
                source=OWNERS[owner] if k == "diameter" else "direct",
            )
            for k in fields
        )
    return tokens, links


def word(w):
    return "#" if w.startswith("@") else w


class Network(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Embedding(n, 32, padding_idx=0)
        self.local = nn.Conv1d(32, 48, 5, padding=2)
        self.context = nn.Conv1d(48, 48, 3, padding=1)
        self.feature = nn.Linear(48, len(OPS))
        self.owner = nn.Linear(48, len(OWNERS))
        self.role = nn.Linear(96, len(ROLES))

    def forward(self, ids):
        mask = ids.eq(0).unsqueeze(1)
        if self.training:
            ids = ids.masked_fill((ids > 2) & (torch.rand(ids.shape) < 0.045), 1)
        h = F.gelu(self.local(self.embed(ids).transpose(1, 2))).masked_fill(mask, 0)
        h = F.gelu(self.context(h))
        pooled = h.masked_fill(mask, -1e6).amax(2)
        joined = torch.cat([h.transpose(1, 2), pooled[:, None, :].expand(-1, h.shape[2], -1)], 2)
        return self.feature(pooled), self.owner(pooled), self.role(joined)


def encode(words, vocab):
    return [vocab.get(word(w), 1) for w in words]


def pad(data, fill=0):
    n = max(map(len, data))
    return torch.tensor([x + [fill] * (n - len(x)) for x in data])


def train(data, out):
    if digest(data.read_bytes()) != read(PREVIOUS / "manifest.json")["hashes"]["fit"]:
        raise ValueError("unexpected fitting data")
    torch.set_num_threads(3)
    torch.manual_seed(91)
    rng = random.Random(91)
    start = time.monotonic()
    groups = {k: [] for k in ("train", "validation")}
    for r in rows(data):
        groups[r["split"]].extend(labels(r))
    vocab = {"#": 2}
    for w in sorted({word(w) for s, *_ in groups["train"] for w in s} - {"#"}):
        vocab[w] = len(vocab) + 2
    batches = {
        k: [(encode(w, vocab), a, b, c) for w, a, b, c in group] for k, group in groups.items()
    }
    net = Network(len(vocab) + 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    out.mkdir(parents=True, exist_ok=False)
    history = []
    best = float("inf")
    for epoch in range(16):
        losses = {}
        for split, items in batches.items():
            fitting = split == "train"
            net.train(fitting)
            if fitting:
                rng.shuffle(items)
            total = 0
            with torch.set_grad_enabled(fitting):
                for j in range(0, len(items), 128):
                    x, a, b, c = zip(*items[j : j + 128])
                    op, owner, role = net(pad(x))
                    target = pad(c, -100)
                    loss = F.cross_entropy(op, torch.tensor(a)) + F.cross_entropy(
                        owner, torch.tensor(b)
                    )
                    if (target >= 0).any():
                        loss = loss + F.cross_entropy(role.flatten(0, 1), target.flatten())
                    if fitting:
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
                dict(schema=1, weights=net.state_dict(), vocab=vocab, epoch=epoch + 1),
                out / "model.pt",
            )
    write_json(
        out / "model.json",
        dict(
            history=history,
            parameters=sum(p.numel() for p in net.parameters()),
            seconds=time.monotonic() - start,
            clauses={k: len(v) for k, v in groups.items()},
            selected_epoch=1 + min(range(len(history)), key=lambda i: history[i]["validation"]),
            fit_sha256=digest(data.read_bytes()),
            checkpoint_sha256=digest((out / "model.pt").read_bytes()),
        ),
    )


def load(path=WEIGHTS):
    torch.set_num_threads(1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != 1:
        raise ValueError("unsupported checkpoint")
    net = Network(len(state["vocab"]) + 2)
    net.load_state_dict(state["weights"])
    return net.eval(), state["vocab"]


@torch.inference_mode()
def local(parser, prompt):
    net, vocab = parser
    parts, values = clauses(prompt)
    logits = net(pad([encode(w, vocab) for w in parts]))
    predicted = []
    scores = []
    for i, words in enumerate(parts):
        op = OPS[int(logits[0][i].argmax())]
        owner = int(logits[1][i].argmax())
        scores.extend(float(x[i].softmax(-1).max()) for x in logits[:2])
        fields = FIELDS[op].split()
        if owner:
            if "diameter" not in fields:
                raise ValueError("Unexpected diameter link.")
            fields.remove("diameter")
        mentions = [(j, w) for j, w in enumerate(words) if w.startswith("@")]
        if len(mentions) != len(fields):
            raise ValueError("Use one sentence per feature and state each independent size once.")
        roles = logits[2][i].log_softmax(-1)
        order = max(
            permutations(fields),
            key=lambda p: sum(float(roles[j, ROLES.index(k)]) for (j, _), k in zip(mentions, p)),
        )
        scores.extend(float(roles[j, ROLES.index(k)].exp()) for (j, _), k in zip(mentions, order))
        predicted.append((op, owner, {k: w for (_, w), k in zip(mentions, order)}))
    tokens, links = assemble(predicted)
    compile_graph(tokens, values)
    return dict(
        tokens=tokens,
        links=links,
        score=min(scores),
        clauses=[" ".join(p) for p in parts],
        unknown=sorted({w for p in parts for w in p if word(w) not in vocab}),
    )


def predict(parser, baseline, prompt):
    text, values = normalize(prompt)
    prior = inspect_prompt(baseline, prompt)
    try:
        detail = local(parser, prompt)
    except ValueError as exc:
        detail = dict(tokens=[], error=str(exc))
    tokens = detail["tokens"] or prior["tokens"]
    if not tokens:
        raise ValueError("Could not propose a recipe.")
    return dict(
        prompt=prompt,
        text=text,
        values=values,
        tokens=tokens,
        operations=describe(tokens, values),
        local=detail,
        previous=prior["tokens"],
        agreement=tokens == prior["tokens"] and bool(detail["tokens"]),
        review_required=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "predict"])
    p.add_argument("prompt", nargs="?")
    p.add_argument("--fit", type=Path, default=Path("runs/language/fit.jsonl"))
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    a = p.parse_args()
    if a.action == "train":
        train(a.fit, a.output or Path("runs/binding"))
    else:
        if not a.prompt:
            p.error("supply a prompt")
        old, _ = load_policy(ROOT / "weights/language.pt", PREVIOUS / "policy.json")
        try:
            r = predict(load(a.checkpoint), old, a.prompt)
        except ValueError as exc:
            p.error(str(exc))
        if a.output:
            with a.output.open("x") as f:
                json.dump(r, f, indent=2)
        else:
            print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
