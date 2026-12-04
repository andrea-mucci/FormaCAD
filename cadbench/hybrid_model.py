"""Predict a short CAD operation sequence and pointers to measured values.

Only normalized text enters the network. Exact grammar decoding enforces
operation order, argument counts and coverage of the input measurements.
"""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from .fixtures import write_json, write_rows

# The decoder can choose an empty optional zone. Its arguments have an
# explicit empty class too, so the independent baseline can get arity wrong.
ZONES = (
    ("plate", "disk"),
    ("", "bore", "square", "boss", "pocket"),
    ("", "xholes", "yholes", "xposts", "yposts"),
    ("", "corners", "studs"),
)
ARITY = {
    "": 0,
    "plate": 3,
    "disk": 2,
    "bore": 1,
    "square": 1,
    "boss": 2,
    "pocket": 2,
    "xholes": 1,
    "yholes": 1,
    "xposts": 2,
    "yposts": 2,
    "corners": 1,
    "studs": 2,
}
OPS = tuple(ARITY)
WIDTHS = (3, 2, 2, 2)
START = (0, 3, 5, 7)
MAX_SLOTS = sum(WIDTHS)
SPLITS = ("train", "validation", "dimensions", "wording", "test", "challenge")
PIECES = re.compile(r"@\d+|[\w]+|[^\s\w]", re.UNICODE)
MAX_WORDS = 256


def parse(tokens, n_slots):
    """Convert a well-formed sequence to four operation and nine pointer labels."""
    if type(n_slots) is not int or not 1 <= n_slots <= MAX_SLOTS or not isinstance(tokens, list):
        raise ValueError("invalid slot count or token list")
    ops = [0] * len(ZONES)
    args = [0] * MAX_SLOTS
    refs = {f"@{i}": i + 1 for i in range(n_slots)}
    pos = 0
    for z, zone in enumerate(ZONES):
        op = tokens[pos] if pos < len(tokens) and tokens[pos] in zone and tokens[pos] else ""
        if not op:
            if z == 0:
                raise ValueError("missing stock")
            continue
        ops[z] = OPS.index(op)
        pos += 1
        for j in range(ARITY[op]):
            if pos >= len(tokens) or not isinstance(tokens[pos], str) or tokens[pos] not in refs:
                raise ValueError("missing or invalid slot")
            args[START[z] + j] = refs[tokens[pos]]
            pos += 1
    if pos != len(tokens) or not set(refs.values()).issubset(args):
        raise ValueError("unexpected operation or unused slot")
    return ops, args


def valid(tokens, n_slots):
    try:
        parse(tokens, n_slots)
        return True
    except ValueError:
        return False


def flatten(ops, args):
    result = []
    for z, op in enumerate(ops):
        if op:
            result.append(OPS[op])
        for v in args[START[z] : START[z] + WIDTHS[z]]:
            if v:
                result.append(f"@{v - 1}")
    return result


def decode(op_scores, arg_scores, constrained=True):
    """Maximum total score, including the scores of inactive positions.

    For a fixed arity tuple, operation choices are independent. Each active
    argument would prefer its best slot. To guarantee coverage, reserve one
    distinct argument per slot with minimum total regret (rectangular assignment).
    All other arguments can keep their preferred slots, including repeats.
    """
    n = arg_scores.shape[1] - 1
    if (
        op_scores.shape != (4, len(OPS))
        or arg_scores.shape != (9, n + 1)
        or not 1 <= n <= MAX_SLOTS
    ):
        raise ValueError("invalid score dimensions")
    if not (np.isfinite(op_scores).all() and np.isfinite(arg_scores).all()):
        raise ValueError("nonfinite logits")
    if not constrained:
        return flatten(op_scores.argmax(1), arg_scores.argmax(1))
    choices = []
    for z, zone in enumerate(ZONES):
        best = {}
        for op in zone:
            k = ARITY[op]
            j = OPS.index(op)
            if k not in best or op_scores[z, j] > op_scores[z, best[k]]:
                best[k] = j
        choices.append(list(best.items()))
    high = -math.inf
    result = None
    for config in itertools.product(*choices):
        active = [START[z] + j for z, (k, _) in enumerate(config) for j in range(k)]
        if len(active) < n:
            continue
        ops = [op for _, op in config]
        scores = arg_scores[active, 1:]
        selected = scores.argmax(1)
        regret = scores.max(1, keepdims=True) - scores
        row, col = linear_sum_assignment(regret)
        selected[row] = col
        args = np.zeros(MAX_SLOTS, dtype=int)
        args[active] = selected + 1
        score = op_scores[np.arange(4), ops].sum() + arg_scores[np.arange(MAX_SLOTS), args].sum()
        if score > high:
            high = score
            result = flatten(ops, args)
    if not valid(result, n):
        raise RuntimeError("grammar decoder found no complete sequence")
    return result


def pieces(text):
    if not isinstance(text, str):
        raise ValueError("expected normalized prompt")
    words = PIECES.findall(text.lower())
    slots = {w for w in words if w.startswith("@")}
    if (
        not 1 <= len(words) <= MAX_WORDS
        or not 1 <= len(slots) <= MAX_SLOTS
        or slots != {f"@{i}" for i in range(len(slots))}
    ):
        raise ValueError("expected contiguous @0-based slots in a bounded prompt")
    return words, len(slots)


def vocabulary(rows):
    # Zero pads, one represents unknown words and two represents ANY measurement.
    return {
        w: i + 3
        for i, w in enumerate(
            sorted({w for r in rows for w in pieces(r["text"])[0] if not w.startswith("@")})
        )
    }


def encode(text, vocab):
    words, n = pieces(text)
    ids = [2 if w.startswith("@") else vocab.get(w, 1) for w in words]
    slots = [int(w[1:]) + 1 if w.startswith("@") else 0 for w in words]
    return ids, slots, n


def inputs(examples):
    width = max(len(e[0]) for e in examples)
    return tuple(torch.tensor([e[j] + [0] * (width - len(e[j])) for e in examples]) for j in (0, 1))


class Local(nn.Module):
    """Preserve nearby words and word order around each measured value."""

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, 5, padding=2)
        self.out = nn.Linear(d, d)

    def forward(self, x, mask):
        h = self.norm(x).masked_fill(mask, 0)
        return (x + self.out(F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2)))).masked_fill(
            mask, 0
        )


class Network(nn.Module):
    """Parallel sequence decoder. Each query predicts one operation or argument."""

    def __init__(self, size, d=64):
        super().__init__()
        self.embed = nn.Embedding(size, d, padding_idx=0)
        self.local = nn.ModuleList([Local(d), Local(d)])
        self.context = nn.TransformerEncoderLayer(
            d, 4, d * 2, dropout=0.05, batch_first=True, activation="gelu"
        )
        self.queries = nn.Parameter(torch.randn(1, 13, d) * 0.2)
        self.read = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.ops = nn.Linear(d, len(OPS))
        self.empty = nn.Linear(d, 1)
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)

    def forward(self, ids, slots):
        mask = ids == 0
        if self.training:
            ids = ids.masked_fill((ids > 2) & (torch.rand(ids.shape, device=ids.device) < 0.025), 1)
        x = self.embed(ids)
        for layer in self.local:
            x = layer(x, mask[..., None])
        x = self.context(x, src_key_padding_mask=mask)
        queries = self.queries.expand(len(ids), -1, -1)
        h, _ = self.read(queries, x, x, key_padding_mask=mask, need_weights=False)
        h = self.norm(h + queries)
        args = h[:, 4:]
        scores = self.query(args) @ self.key(x).transpose(1, 2) / math.sqrt(x.size(-1))
        # If a reference occurs several times, attend to its most informative mention.
        pointers = scores.new_full((len(ids), MAX_SLOTS, MAX_SLOTS + 1), -1e9)
        pointers = pointers.scatter_reduce(2, slots[:, None, :].expand_as(scores), scores, "amax")
        return self.ops(h[:, :4]), torch.cat([self.empty(args), pointers[:, :, 1:]], dim=-1)


class Predictor:
    def __init__(self, model, vocab):
        self.model = model.eval()
        self.vocab = vocab

    @torch.inference_mode()
    def scores(self, texts):
        examples = [encode(text, self.vocab) for text in texts]
        op, arg = self.model(*inputs(examples))
        return [
            (a, b[:, : n + 1])
            for a, b, (_, _, n) in zip(op.numpy(), arg.numpy(), examples, strict=True)
        ]

    def predict(self, text, constrained=True):
        return decode(*self.scores([text])[0], constrained=constrained)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != "hybrid-pointer/1" or tuple(state["ops"]) != OPS:
        raise ValueError("wrong checkpoint schema")
    model = Network(len(state["vocab"]) + 3)
    model.load_state_dict(state["weights"])
    return Predictor(model, state["vocab"])


def rows_by_split(raw):
    parts = {s: [] for s in SPLITS}
    seen = set()
    texts = {}
    for line in raw.splitlines():
        r = json.loads(line)
        split = r["split"]
        if split not in parts or r["id"] in seen:
            raise ValueError("unknown split or duplicate id")
        words, n = pieces(r["text"])
        if len(r["values"]) != n:
            raise ValueError("slot count differs from values")
        parse(r["tokens"], n)
        # Different numeric combinations can legitimately share normalized wording.
        key = tuple(words)
        if key in texts and texts[key] != r["tokens"]:
            raise ValueError("ambiguous normalized task")
        texts[key] = r["tokens"]
        seen.add(r["id"])
        parts[split].append(r)
    if not parts["train"] or not parts["validation"]:
        raise ValueError("training and validation required")
    return {k: v for k, v in parts.items() if v}


def epoch(model, examples, opt=None, rng=None):
    model.train(opt is not None)
    order = list(examples)
    if rng:
        rng.shuffle(order)
    total = 0.0
    with torch.set_grad_enabled(opt is not None):
        for i in range(0, len(order), 48):
            batch = order[i : i + 48]
            a, b = model(*inputs(batch))
            op = torch.tensor([e[3] for e in batch])
            arg = torch.tensor([e[4] for e in batch])
            loss = (
                F.cross_entropy(a.flatten(0, 1), op.flatten(), reduction="sum")
                + F.cross_entropy(b.flatten(0, 1), arg.flatten(), reduction="sum")
            ) / (len(batch) * 13)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            total += loss.item() * len(batch)
    return total / len(order)


def evaluate(predictor, rows):
    results = []
    metrics = Counter(
        total=len(rows), exact=0, unconstrained_exact=0, valid=0, unconstrained_valid=0
    )
    for i in range(0, len(rows), 64):
        batch = rows[i : i + 64]
        scores = predictor.scores([r["text"] for r in batch])
        for row, logits in zip(batch, scores, strict=True):
            record = {"id": row["id"]}
            for key, constrained, prefix in [
                ("tokens", True, ""),
                ("unconstrained", False, "unconstrained_"),
            ]:
                pred = decode(*logits, constrained=constrained)
                record[key] = pred
                metrics[prefix + "valid"] += valid(pred, len(row["values"]))
                metrics[prefix + "exact"] += pred == row["tokens"]
            results.append(record)
    return results, dict(metrics)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def train(data, out, threads=3, epochs=28, seed=73):
    if threads < 1 or epochs < 1:
        raise ValueError("positive threads and epochs required")
    raw = Path(data).read_bytes()
    parts = rows_by_split(raw)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    vocab = vocabulary(parts["train"])
    examples = {
        s: [(*encode(r["text"], vocab), *parse(r["tokens"], len(r["values"]))) for r in parts[s]]
        for s in ("train", "validation")
    }
    model = Network(len(vocab) + 3)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    start = time.monotonic()
    history = []
    best = math.inf
    checkpoint = out / "model.pt"
    for i in range(epochs):
        opt.param_groups[0]["lr"] = 0.0003 + 0.0027 * (1 + math.cos(math.pi * i / epochs)) / 2
        fit = epoch(model, examples["train"], opt, rng)
        validation = epoch(model, examples["validation"])
        history.append(dict(epoch=i + 1, train_loss=fit, validation_loss=validation))
        print(i + 1, round(fit, 5), round(validation, 5), flush=True)
        if validation < best:
            best = validation
            torch.save(
                dict(
                    schema="hybrid-pointer/1",
                    ops=OPS,
                    vocab=vocab,
                    epoch=i + 1,
                    weights=model.state_dict(),
                    data_sha256=digest(raw),
                ),
                checkpoint,
            )
    elapsed = time.monotonic() - start
    predictor = load(checkpoint)
    if not math.isclose(epoch(predictor.model, examples["validation"]), best, rel_tol=1e-5):
        raise ValueError("checkpoint replay mismatch")
    predictions = []
    metrics = {}
    for split, rows in parts.items():
        if split == "train":
            continue
        pred, counts = evaluate(predictor, rows)
        metrics[split] = counts
        predictions.extend(pred)
    write_rows(out / "predictions.jsonl", predictions)
    report = dict(
        schema="hybrid-pointer/1",
        scope="Project-authored synthetic pilot. Exact sequence and structural validity only. Geometry requires separate checks.",
        parameters=sum(p.numel() for p in model.parameters()),
        vocabulary=len(vocab) + 3,
        epochs=epochs,
        selected_epoch=min(history, key=lambda h: h["validation_loss"])["epoch"],
        seed=seed,
        threads=threads,
        torch=str(torch.__version__),
        history=history,
        metrics=metrics,
        rows={s: len(r) for s, r in parts.items()},
        training_seconds=elapsed,
        total_seconds=time.monotonic() - start,
        checkpoint_sha256=digest(checkpoint.read_bytes()),
        data_sha256=digest(raw),
    )
    write_json(out / "report.json", report)
    print(json.dumps(metrics, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--seed", type=int, default=73)
    a = p.parse_args()
    train(a.data, a.output, a.threads, a.epochs, a.seed)


if __name__ == "__main__":
    main()
