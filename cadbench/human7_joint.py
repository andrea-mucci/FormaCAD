"""Measure transfer and program retention after adapting a copy of the Gen-7 encoder."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch
from torch import nn

from . import human4 as h, human5, human7, whole7 as w, whole7_data, whole7_eval
from .hybrid_native import require

OUT = human7.OUT.with_name("joint.json")
SEEDS = (7011, 7012, 7013)
BINS = 1024
EPOCHS = 8
BATCH = 24
ADAPTER_LR = 0.004
ENCODER_LR = 0.00015


def corpus(repo, freecad, occt):
    old = human5.records(repo, freecad)
    new = list(human7.occt(occt))
    human7.validate(old, new)
    manifest = json.loads(human7.OUT.read_text())
    frozen = json.loads(human5.OUT.read_text())["rows"]
    expected = [r for r in frozen if r["split"] == "train"] + manifest["rows"]

    def signature(rows):
        return sorted((r["split"], r["label"], r["text_sha256"]) for r in rows)

    require(
        signature(old + new) == signature(expected), "Use the published adviser corpus and splits"
    )
    return old + new


def encode(texts, vocab):
    # The program vocabulary is tiny. Supply a hashed spelling vector per word,
    # retaining a pretrained word embedding wherever an exact token exists.
    words = [re.findall("[a-z]+", text.lower())[: w.LIMIT] for text in texts]
    require(all(words), "Need words in each excerpt")
    shape = (len(words), max(map(len, words)))
    ids = torch.zeros(shape, dtype=torch.long)
    lengths = torch.tensor(list(map(len, words)))
    spelling = torch.zeros((*shape, BINS))
    for i, row in enumerate(words):
        for j, word in enumerate(row):
            ids[i, j] = vocab.get(word, 0)
            grams = set(h.grams(word)) or {word}
            spelling[i, j, [h.bucket(g) % BINS for g in grams]] = 1
    return ids, nn.functional.normalize(spelling, dim=-1), lengths


class Classifier(nn.Module):
    def __init__(self, base, update):
        super().__init__()
        self.program = deepcopy(base).requires_grad_(False)
        self.program.encoder.requires_grad_(update)
        width = self.program.embed.embedding_dim
        self.adapter = nn.Linear(BINS, width, bias=False)
        self.out = nn.Linear(width, len(h.LABELS))

    def forward(self, ids, spelling, lengths):
        p = self.program
        n = int(lengths.max())
        index = torch.arange(n)
        pad = index[None, :] >= lengths[:, None]
        x = p.embed(ids[:, :n]) + self.adapter(spelling[:, :n])
        x = x + p.local(x.transpose(1, 2)).transpose(1, 2) + 0.35 * p.pos(index)
        x = p.encoder(x, src_key_padding_mask=pad)
        pooled = x.masked_fill(pad[:, :, None], 0).sum(1) / lengths[:, None]
        return self.out(pooled)


def fit(base, vocab, rows, seed, update, epochs=EPOCHS, *, classifier=Classifier):
    require(rows and all(r["split"] == "train" for r in rows), "Training split only")
    torch.manual_seed(seed)
    model = classifier(base, update).train()
    x = encode([r["text"] for r in rows], vocab)
    y = torch.tensor([h.LABELS.index(r["label"]) for r in rows])
    opt = torch.optim.AdamW(
        [
            dict(params=[*model.adapter.parameters(), *model.out.parameters()], lr=ADAPTER_LR),
            dict(params=model.program.encoder.parameters(), lr=ENCODER_LR),
        ]
    )
    shuffle = torch.Generator().manual_seed(seed + 100)
    for _ in range(epochs):
        for ids in torch.randperm(len(rows), generator=shuffle).split(BATCH):
            loss = nn.functional.cross_entropy(model(*(t[ids] for t in x)), y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    changed = [
        k for k, v in model.program.state_dict().items() if not torch.equal(v, base.state_dict()[k])
    ]
    require(
        bool(changed) == update and all(k.startswith("encoder.") for k in changed),
        "Unexpected weight changes",
    )
    return model.eval()


@torch.inference_mode()
def classify(model, vocab, rows):
    scores = {}
    for split in sorted({r["split"] for r in rows}):
        require(split != "train", "Evaluation split only")
        group = [r for r in rows if r["split"] == split]
        logits = model(*encode([r["text"] for r in group], vocab))
        labels = [h.LABELS[i] for i in logits.argmax(1).tolist()]
        scores[split] = dict(
            total=len(group),
            correct=sum(r["label"] == label for r, label in zip(group, labels, strict=True)),
            predictions={r["text_sha256"]: label for r, label in zip(group, labels, strict=True)},
        )
    return scores


def retention(path):
    scores = {}
    for i, row in enumerate(whole7_data.evaluation()):
        words, values = w.tokens(row["text"])
        target = whole7_data.supervise(row["text"], row["request"])["trace"]
        result = whole7_eval.score(words, values, target, row["request"], path)
        group = scores.setdefault(
            row["suite"], dict(total=0, raw=0, exact=0, raw_misses=[], exact_misses=[])
        )
        group["total"] += 1
        for key in ("raw", "exact"):
            group[key] += int(result[key])
            if not result[key]:
                group[key + "_misses"].append(i)
    return scores


def experiment(rows, path):
    torch.set_num_threads(1)
    base, vocab = w.load(path)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] != "train"]
    before = retention(path)
    report = dict(
        program_sha256=sha256(path.read_bytes()).hexdigest(),
        manifest_sha256=sha256(human7.OUT.read_bytes()).hexdigest(),
        train=len(train),
        epochs=EPOCHS,
        batch=BATCH,
        bins=BINS,
        adapter_lr=ADAPTER_LR,
        encoder_lr=ENCODER_LR,
        before=before,
        runs=[],
    )
    with TemporaryDirectory() as tmp:
        for seed in SEEDS:
            for update in (False, True):
                model = fit(base, vocab, train, seed, update)
                scores = classify(model, vocab, test)
                # Save only a temporary generator for the production autoregressive decoder.
                trial = Path(tmp) / f"{seed}-{update}.pt"
                torch.save(
                    dict(vocab=vocab, small=checkpoint["small"], state=model.program.state_dict()),
                    trial,
                )
                after = retention(trial)
                require(update or after == before, "Frozen baseline changed CAD output")
                report["runs"].append(
                    dict(
                        seed=seed,
                        update_encoder=update,
                        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        language=scores,
                        after=after,
                    )
                )
                print(
                    seed,
                    update,
                    [s["correct"] for s in scores.values()],
                    [s["exact"] for s in after.values()],
                    flush=True,
                )
    w.load.cache_clear()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("--freecad", type=Path)
    p.add_argument("--occt", type=Path)
    p.add_argument("--weights", type=Path, default=w.WEIGHTS)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    report = experiment(corpus(a.repo, a.freecad, a.occt), a.weights)
    if a.verify:
        require(json.loads(a.output.read_text()) == report, "Refit decisions changed")
    else:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2) + "\n")
