"""Shared section transformer for plate operations, group sizes and reference pointers.

Headings are in mention order, repeated for expanded instances. A reference has
a nonempty set of compatible zero-based source indices. The caller resolves
units, geometry, ambiguity and whether a live relationship was actually stated.
"""

import os
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/model15.pt"
KINDS = ("boss", "hole", "pocket", "rectangle", "slot_x", "slot_y")
SCHEMA = "formacad.sections.v1"
LIMIT = 16
IGNORE = -100
SINGULAR = dict(
    recesses="recess",
    bosses="boss",
    cavities="cavity",
    matches="match",
    linked="link",
    tracks="follow",
)


def words(text):
    require(isinstance(text, str) and 0 < len(text.strip()) <= 1024, "Expected a short phrase.")
    return [
        SINGULAR.get(w, w[:-1] if w.endswith("s") and not w.endswith("ss") else w)
        for w in re.findall(r"[a-z]+|[0-9]+", text.lower())
    ]


class Net(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        d = 48
        self.embed = nn.Embedding(len(vocab) + 1, d, padding_idx=0)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 96, 0.05, batch_first=True, activation="gelu"),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.kind = nn.Linear(d, len(KINDS))
        self.count = nn.Linear(d, 2)
        self.rank = nn.Embedding(LIMIT, d)
        self.reverse = nn.Embedding(LIMIT, d)
        self.key = nn.Linear(d * 3, d)
        self.query = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def pool(self, x):
        # Unknown filler words and padding contribute no evidence.
        return self.embed(x).sum(-2) / x.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()

    def forward(self, headings, phrases, eligible):
        states = self.encoder(self.pool(headings), src_key_padding_mask=~headings.any(-1))
        # Relative rank is computed *within* each caller-supplied candidate set.
        left = (eligible.cumsum(-1) - 1).clamp_min(0)
        right = (eligible.flip(-1).cumsum(-1).flip(-1) - 1).clamp_min(0)
        context = states[:, None].expand(-1, phrases.size(1), -1, -1)
        keys = self.key(torch.cat([context, self.rank(left), self.reverse(right)], -1))
        query = self.query(self.pool(phrases))
        scores = (keys * query.unsqueeze(-2)).sum(-1) / keys.size(-1) ** 0.5
        return self.kind(states), self.count(states), scores.masked_fill(~eligible, -1e9)


def _tokens(text, vocab):
    ids = [vocab[w] for w in words(text) if w in vocab]
    require(0 < len(ids) <= 64, "Unrecognized or overly long section or reference.")
    return torch.tensor(ids)


def batch(rows, vocab):
    """None masks individual labels. Missing label lists mask their entire heads."""
    require(bool(rows), "Supply some rows.")
    n = len(rows)
    m = max(len(row["headings"]) for row in rows)
    k = max(1, max(len(row.get("references", [])) for row in rows))
    require(1 <= m <= LIMIT and k <= 64, "Too many sections or references.")
    headings = torch.zeros(n, m, 64, dtype=torch.long)
    phrases = torch.zeros(n, k, 64, dtype=torch.long)
    eligible = torch.zeros(n, k, m, dtype=torch.bool)
    ops = torch.full((n, m), IGNORE)
    counts_y = torch.full_like(ops, IGNORE)
    sources = torch.full((n, k), IGNORE)
    for i, row in enumerate(rows):
        size = len(row["headings"])
        ops_y = row.get("operations", [None] * size)
        sizes = row.get("counts", [None] * size)
        require(0 < size == len(ops_y) == len(sizes), "Misaligned section labels.")
        for j, heading in enumerate(row["headings"]):
            ids = _tokens(heading, vocab)
            headings[i, j, : len(ids)] = ids
            if ops_y[j] is not None:
                require(ops_y[j] in KINDS, "Unknown operation.")
                ops[i, j] = KINDS.index(ops_y[j])
            if sizes[j] is not None:
                require(type(sizes[j]) is int and sizes[j] in (1, 2), "Invalid group size.")
                counts_y[i, j] = sizes[j] - 1
        for j, ref in enumerate(row.get("references", [])):
            choices = ref["candidates"]
            require(
                bool(choices)
                and all(type(c) is int and 0 <= c < size for c in choices)
                and len(set(choices)) == len(choices),
                "Invalid reference candidates.",
            )
            ids = _tokens(ref["phrase"], vocab)
            phrases[i, j, : len(ids)] = ids
            eligible[i, j, choices] = True
            source = ref.get("source")
            if source is not None:
                require(
                    type(source) is int and source in choices, "Reference outside candidate set."
                )
                sources[i, j] = source
    return (headings, phrases, eligible), (ops, counts_y, sources)


def objective(outputs, labels):
    terms = []
    for logits, target in zip(outputs, labels, strict=True):
        active = target.ne(IGNORE)
        if active.any():
            terms.append(cross_entropy(logits[active], target[active]))
    return sum(terms) if terms else None


def save(net, path, *, private):
    payload = dict(
        schema=SCHEMA, kinds=list(KINDS), vocab=net.vocab, private=private, state=net.state_dict()
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if private:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            torch.save(payload, f)
    else:
        with path.open("wb") as f:
            torch.save(payload, f)


def load(path=WEIGHTS):
    data = torch.load(path, map_location="cpu", weights_only=True)
    require(
        data.get("schema") == SCHEMA and data.get("kinds") == list(KINDS),
        "Expected a Gen-15 section model.",
    )
    with torch.random.fork_rng(devices=[]):
        net = Net(data["vocab"])
    net.load_state_dict(data["state"])
    return net.eval()


@torch.inference_mode()
def _predict(model, headings, refs=()):
    inputs, _ = batch([dict(headings=headings, references=refs)], model.vocab)
    return tuple(x[0] for x in model(*inputs))


def operation_scores(model, headings):
    return [
        dict(zip(KINDS, p, strict=True)) for p in _predict(model, headings)[0].softmax(-1).tolist()
    ]


def operations(model, headings):
    return [max(row, key=row.get) for row in operation_scores(model, headings)]


def counts(model, headings):
    return (_predict(model, headings)[1].argmax(-1) + 1).tolist()


def reference_scores(model, headings, phrase, candidates):
    ref = dict(phrase=phrase, candidates=list(candidates))
    p = _predict(model, headings, [ref])[2][0].softmax(-1)
    return {j: float(p[j]) for j in ref["candidates"]}


def reference(model, headings, phrase, candidates):
    p = reference_scores(model, headings, phrase, candidates)
    return max(p, key=p.get)


def finetune(rows, output, *, path=WEIGHTS, epochs=5):
    """Adapt only observed labels. Save a new private checkpoint without raw records."""
    require(type(epochs) is int and epochs > 0, "Expected positive epochs.")
    require(Path(output).resolve() != WEIGHTS.resolve(), "Keep the public checkpoint unchanged.")
    net = load(path)
    inputs, targets = batch(list(rows), net.vocab)
    require(any(t.ne(IGNORE).any() for t in targets), "No supervised labels.")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1515)
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001, weight_decay=0)
        for _ in range(epochs):
            loss = objective(net(*inputs), targets)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
    save(net, output, private=True)
    return net.eval()
