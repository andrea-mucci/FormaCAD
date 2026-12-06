"""Learn operation starts, then partition the original text without regenerating numbers."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import time

import torch
from torch import nn

from . import general as g
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/segment3.pt"
OUT = ROOT / "results/gen3"
SEED = 907
BREAK = re.compile(r"[;]|\.(?!\d)")
WORD = re.compile(r"[a-z]+|\d+(?:\.\d+)?|[^\s]", re.I)
# Cleanup only runs after the network chooses a boundary.
JOIN = re.compile(
    r"[\s,.;:]+(?:and then|and also|and|then|next|also|plus|finally|with|"
    r"followed by|as well as|after that|along with|together with|before you|"
    r"after which|in addition|and finish with|and lastly|now|lastly|subsequently)$",
    re.I,
)
SEP = {
    "train": [
        ". ",
        "; ",
        ", ",
        " ",
        " and ",
        ", then ",
        " and then ",
        ", plus ",
        ", next ",
        " with ",
    ],
    "validation": [". ", ", ", " and also ", ", finally ", "; then ", " now "],
    "test": [" followed by ", ", after that ", " along with ", ", and lastly ", " as well as "],
}
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)")
MEASURES = {"<length>", "<angle>", "<link>"}


def tokens(text):
    """Emit normalized symbols and exact offsets, treating each copied value as atomic."""

    def mask(m):
        return " " * len(m[0])

    visible = g.COPY.sub(mask, g.u.ANGLE.sub(mask, text))
    last = 0
    for m in g.MARK.finditer(visible):
        for w in WORD.finditer(text, last, m.start()):
            yield w[0].lower(), w.start()
        yield ("<link>" if m[3] else "<angle>" if m[4] else "<length>"), m.start()
        last = m.end()
    for w in WORD.finditer(text, last):
        yield w[0].lower(), w.start()


def dataset(split):
    """One augmentation per source, with separate base designs and connectors per split."""
    from .ops2 import sources

    rng = random.Random(f"seg-{SEED}-{split}")
    for i, (family, row) in enumerate(sources("train" if split == "train" else "validation")):
        if split != "train" and (i % 2 == 0) != (split == "validation"):
            continue
        parts = [s.strip() for s in BREAK.split(row["prompt"].strip().removesuffix("."))]
        require(len(parts) == 1 + len(row["request"]["features"]), "Unexpected source boundaries")
        parts.insert(rng.randrange(len(parts)), parts.pop(0))
        clauses = []
        text = ""
        starts = []
        for j, part in enumerate(parts):
            if rng.random() < 0.65:
                part = part.lower()
            # A single operation can span several sentences. Keep decimal points intact.
            if rng.random() < 0.55:
                part = re.sub(r", ", lambda _: rng.choice([", ", ". ", "; "]), part)
            if j:
                text += rng.choice(SEP[split])
                starts.append(len(text))
            text += part
            clauses.append(BREAK.sub(",", part))
        yield dict(source=family, id=row["id"], text=text + ".", starts=starts, clauses=clauses)


def clean(fragment):
    return BREAK.sub(",", fragment.strip(" \n\t\r,;."))


class Tagger(nn.Module):
    """Bidirectional dilated convolutions see nearby operation and measurement words."""

    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 32, padding_idx=0)
        self.layers = nn.ModuleList(
            nn.Conv1d(32, 32, 5, dilation=d, padding=2 * d) for d in (1, 2, 4, 2)
        )
        self.out = nn.Conv1d(32, 1, 1)

    def forward(self, x):
        mask = (x != 0).unsqueeze(1)
        h = self.emb(x).transpose(1, 2)
        for layer in self.layers:
            h = (h + torch.relu(layer(h))) * mask
        return self.out(h).squeeze(1)


def boundaries(symbols, scores):
    # Under independent Bernoulli starts a path's log probability differs from
    # the all-negative score by the sum of the chosen logits. Only the best gap
    # at each mention count can be optimal under the 3..6 argument constraint.
    gaps = {}
    n = 0
    for i, ((token, pos), score) in enumerate(zip(symbols, scores, strict=True)):
        if n >= 3 and (token.isalpha() or token in MEASURES or token == "("):
            if n not in gaps or score > gaps[n][0]:
                gaps[n] = (score, pos)
        n += int(token in MEASURES)
    require(6 <= n <= 102, "Supply a plate and one to sixteen fully dimensioned features.")
    gaps[n] = (0, None)
    best = {(0, 0): (0, [])}
    for end, (score, pos) in sorted(gaps.items()):
        for k in range(1, 18):
            if end == n and k < 2:
                continue
            choices = [best[(j, k - 1)] for j in range(end - 6, end - 2) if (j, k - 1) in best]
            if choices:
                value, path = max(choices, key=lambda x: x[0])
                best[end, k] = value + score, path + ([pos] if pos is not None else [])
    paths = [v for (end, _), v in best.items() if end == n]
    require(paths, "No feasible operation segmentation.")
    return max(paths, key=lambda x: x[0])[1]


def partition(text, starts):
    cuts = [0, *starts, len(text)]
    parts = []
    for a, b in zip(cuts, cuts[1:]):
        raw = text[a:b].rstrip(" \n\t\r,;.")
        if b < len(text):
            while m := JOIN.search(raw):
                raw = raw[: m.start()].rstrip(" \n\t\r,;.")
        parts.append(clean(raw))
    require(
        NUMBER.findall(text) == NUMBER.findall(" ".join(parts)),
        "A predicted boundary changed a number.",
    )
    parsed = g.fragments(". ".join(parts))
    require(
        len(parts) == len(parsed) and all(3 <= len(m) <= 6 for _, m in parsed),
        "Check the predicted operation boundaries.",
    )
    return parts


class Segmenter:
    def __init__(self, vocab, model):
        self.vocab = vocab
        self.model = model.eval()

    @torch.inference_mode()
    def predict(self, text):
        require(
            isinstance(text, str) and 0 < len(text) <= 6000, "Supply a short operation description."
        )
        ts = list(tokens(text))
        require(ts, "Supply dimensions.")
        x = torch.tensor([[self.vocab.get(t, 1) for t, _ in ts]])
        return boundaries(ts, self.model(x)[0].tolist())

    def split(self, text):
        return partition(text, self.predict(text))


def load(path=WEIGHTS):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Tagger(len(saved["vocab"]) + 2)
    model.load_state_dict(saved["state"])
    return Segmenter(saved["vocab"], model)


def digest(rows):
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def assess(parser, rows):
    counts = Counter(n=len(rows))
    errors = []
    for row in rows:
        text = row["text"]
        gold = row["starts"]
        want = [len(m) for _, m in g.fragments(". ".join(row["clauses"]))]
        try:
            base = g.parse(text)
            counts["punctuation_groups"] += [len(m) for _, m in base] == want
        except ValueError:
            pass
        try:
            starts = parser.predict(text)
            counts["predicted"] += len(starts)
            counts["gold"] += len(gold)
            counts["matched"] += len(set(starts) & set(gold))
            counts["exact_starts"] += starts == gold
            parts = partition(text, starts)
            counts["groups"] += [len(m) for _, m in g.fragments(". ".join(parts))] == want
            counts["exact_clauses"] += parts == row["clauses"]
            if parts != row["clauses"]:
                errors.append(dict(id=row["id"], starts=starts, gold=gold))
        except ValueError as exc:
            counts["rejected"] += 1
            errors.append(dict(id=row["id"], error=str(exc)))
    return dict(counts, errors=errors)


def batches(examples, rng):
    groups = [examples[i : i + 64] for i in range(0, len(examples), 64)]
    rng.shuffle(groups)
    for group in groups:
        width = max(len(x) for x, _ in group)
        x = torch.tensor([a + [0] * (width - len(a)) for a, _ in group])
        y = torch.tensor([b + [0] * (width - len(b)) for _, b in group], dtype=torch.float32)
        yield x, y


def train(epochs):
    start = time.monotonic()
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    sets = {s: list(dataset(s)) for s in SEP}
    encoded = [(list(tokens(r["text"])), set(r["starts"])) for r in sets["train"]]
    vocab = {t: i + 2 for i, t in enumerate(sorted({t for ts, _ in encoded for t, _ in ts}))}
    examples = []
    for ts, starts in encoded:
        labels = [int(pos in starts) for _, pos in ts]
        require(sum(labels) == len(starts), "Unaligned boundary")
        examples.append(([vocab[t] for t, _ in ts], labels))
    examples.sort(key=lambda e: len(e[0]))
    model = Tagger(len(vocab) + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    report = dict(
        seed=SEED,
        parameters=sum(p.numel() for p in model.parameters()),
        torch=str(torch.__version__),
        data={s: dict(n=len(v), sha256=digest(v)) for s, v in sets.items()},
        history=[],
    )
    best = -1
    WEIGHTS.parent.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in batches(examples, rng):
            if rng.random() < 0.6:
                x = x.masked_fill((torch.rand(x.shape) < 0.04) & (x > 1), 1)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x), y, reduction="none")[
                x != 0
            ].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        scores = assess(Segmenter(vocab, model), sets["validation"])
        scores.pop("errors")
        print(epoch, scores, flush=True)
        report["history"].append(scores)
        if scores["exact_clauses"] > best:
            best = scores["exact_clauses"]
            report["selected"] = epoch
            torch.save(dict(vocab=vocab, state=model.state_dict()), WEIGHTS)
    report["test"] = assess(load(), sets["test"])
    report.update(seconds=time.monotonic() - start, sha256=sha256(WEIGHTS.read_bytes()).hexdigest())
    (OUT / "segment.json").write_text(json.dumps(report, indent=2) + "\n")


def verify():
    report = json.loads((OUT / "segment.json").read_text())
    require(
        sha256(WEIGHTS.read_bytes()).hexdigest() == report["sha256"],
        "Changed segmentation checkpoint.",
    )
    parser = load()
    for split in SEP:
        rows = list(dataset(split))
        require(
            report["data"][split] == dict(n=len(rows), sha256=digest(rows)),
            "Changed segmentation data.",
        )
        if split == "train":
            continue
        result = assess(parser, rows)
        if split == "validation":
            result.pop("errors")
            expected = report["history"][report["selected"] - 1]
        else:
            expected = report["test"]
        require(result == expected, "Changed segmentation evaluation.")
        print(split, {k: v for k, v in result.items() if k != "errors"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.verify:
        verify()
    else:
        require(args.epochs > 0, "Use a positive epoch count.")
        train(args.epochs)
