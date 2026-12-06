"""Train a convolutional control and a local encoder with transformer attention."""

import argparse
from collections import Counter
import hashlib
import json
import math
import random
import time
import torch
from torch import nn
from . import general as g, unified as u
from .hybrid_native import require

ROOT = g.ROOT
OUT = ROOT / "results/frame"
WEIGHTS = ROOT / "weights/frame.pt"
CONTROL = ROOT / "weights/frame-cnn.pt"
CHILD = ("boss_hole", "boss_pocket")
ORD = ("first", "second", "third", "fourth", "previous")
ROLES = [*g.ROLES, "tilt"]
HEADS = g.HEADS | dict(kind=(*g.HEADS["kind"], "compound", *CHILD), parent=ORD)


def reference(words, index):
    names = [w for w in words if w in ORD[:-1]]
    if not names and "previous" in words:
        names = ["previous"]
    require(
        len(set(names)) == 1,
        "Which earlier boss supports this cut? Specify its feature number in words.",
    )
    name = names[0]
    parent = index - 1 if name == "previous" else ORD.index(name) + 1
    require(1 <= parent < index, "The supporting boss must precede the cut.")
    return parent, name


def labels(row):
    clauses = g.parse(row["prompt"])
    choices = []
    examples = []
    offset = 0
    for i, ((words, m), f) in enumerate(
        zip(clauses, [dict(kind="plate"), *row["request"]["features"]], strict=True)
    ):
        roles = row["roles"][offset : offset + len(m)]
        offset += len(m)
        require(
            all(
                t == "link" or (r in ("angle", "tilt")) == (t == "angle")
                for t, r in zip(g.units(m), roles, strict=True)
            ),
            "Incorrect angle labels",
        )
        tags = {k: f[k] for k in HEADS if k in f}
        choices.append((tags.copy(), roles))
        if f["kind"] in CHILD:
            parent, tags["parent"] = reference(words, i)
            require(parent == f["parent"], "Wrong parent reference")
        mapping = g.ROLE_MAPS.get(f["kind"], {})
        it = iter(mapping.get(r, r) for r in roles)
        examples.append(
            (
                words,
                [ROLES.index(next(it)) if w in ("@", "#") else -100 for w in words],
                [v.index(tags[k]) if k in tags else -100 for k, v in HEADS.items()],
            )
        )
    a = u.assemble(clauses, choices)
    require(
        offset == len(row["roles"])
        and a["request"] == row["request"] | dict(edits=[])
        and [b["parameter"] for b in a["bindings"]] == row["bindings"],
        "Incorrect frame labels " + row["id"],
    )
    return examples


def reflection_examples():
    """Contrast identical feature clauses with one, two or four instances."""
    rng = random.Random(219)
    phrases = dict(
        none=["", "one instance", "single only", "just one", "do this once"],
        x=[
            "reflect left to right",
            "reflect right to left",
            "mirror horizontally",
            "duplicate across the vertical centerline",
            "one more at opposite x",
        ],
        y=[
            "reflect bottom to top",
            "reflect top to bottom",
            "mirror vertically",
            "duplicate across the horizontal centerline",
            "one more at opposite y",
        ],
        both=[
            "reflect in both directions",
            "mirror across both centerlines",
            "copy into all four quadrants",
            "mirror left right and top bottom",
        ],
    )
    for i, (words, y, t) in enumerate(g.paraphrases()):
        if i >= 1400:
            break
        # Reuse only clauses with no reflection instruction.
        if t[3] != 0 or "single" in words or "reflection" in words:
            continue
        for j, options in enumerate(phrases.values()):
            tail = rng.choice(options).split()
            yield words + tail, y + [-100] * len(tail), [*t[:3], j, -100]


def supervision():
    from .frame_data import data

    for source, split, (words, y, t) in g.supervision():
        yield source, split, (words, y, [*t, -100])
    for e in reflection_examples():
        yield "reflection", "train", e
    for r in data():
        if r["split"] in ("train", "validation"):
            for e in labels(r):
                yield "frames", r["split"], e


class Transformer(nn.Module):
    """Local word order from convolutions, global clause context from self-attention."""

    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 48, padding_idx=0)
        self.local = nn.ModuleList(nn.Conv1d(48, 48, 5, padding=2) for _ in range(2))
        self.attention = nn.TransformerEncoderLayer(
            48, 4, 96, dropout=0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(48)
        self.role = nn.Linear(48, len(ROLES))
        self.splits = list(map(len, HEADS.values()))
        self.tags = nn.Linear(48, sum(self.splits))
        phase = torch.arange(512)[:, None] * torch.exp(-math.log(10000) * torch.arange(24) / 24)
        self.register_buffer(
            "positions", torch.cat((phase.sin(), phase.cos()), 1), persistent=False
        )

    def forward(self, x):
        valid = x.ne(0)
        h = self.emb(x).transpose(1, 2)
        for layer in self.local:
            h = (h + torch.relu(layer(h))) * valid[:, None, :]
        h = h.transpose(1, 2) + 0.15 * self.positions[: x.shape[1]]
        h = self.norm(self.attention(h, src_key_padding_mask=~valid))
        return self.role(h), self.tags(h.masked_fill(~valid[:, :, None], -torch.inf).amax(1)).split(
            self.splits, 1
        )


def network(kind, n):
    require(kind in ("cnn", "transformer"), "Unknown encoder")
    return Transformer(n) if kind == "transformer" else u.Net(n, ROLES, HEADS)


def train(kind, epochs=14, threads=4):
    start = time.monotonic()
    torch.manual_seed(613)
    torch.set_num_threads(threads)
    sets = {"train": [], "validation": []}
    counts = Counter()
    digest = hashlib.sha256()
    for source, split, e in supervision():
        counts[source + "/" + split] += 1
        digest.update(json.dumps([source, split, e]).encode())
        sets[split].append(e)
    vocab = {w: i + 2 for i, w in enumerate(sorted({w for ws, _, _ in sets["train"] for w in ws}))}
    model = network(kind, len(vocab) + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    pad = nn.utils.rnn.pad_sequence
    for k, rows in sets.items():
        sets[k] = (
            pad([u.encode(w, vocab) for w, _, _ in rows], True),
            pad([torch.tensor(y) for _, y, _ in rows], True, -100),
            torch.tensor([t for _, _, t in rows]),
        )
    history = []
    best = math.inf
    dest = CONTROL if kind == "cnn" else WEIGHTS
    OUT.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(exist_ok=True)
    for epoch in range(1, epochs + 1):
        metrics = dict(epoch=epoch)
        if epoch > epochs - 4:
            opt.param_groups[0]["lr"] = 0.0008
        for k, (x, y, t) in sets.items():
            training = k == "train"
            model.train(training)
            total = 0.0
            rng = torch.Generator().manual_seed(613 + epoch)
            lengths = x.ne(0).sum(1)
            order = (lengths // 8 + torch.rand(len(x), generator=rng)).argsort().split(192)
            with torch.set_grad_enabled(training):
                for j in torch.randperm(len(order), generator=rng):
                    idx = order[j]
                    width = int(lengths[idx].max())
                    z = x[idx, :width]
                    target = y[idx, :width]
                    if training:
                        rate = torch.where(z == vocab[","], 0.18, 0.035)
                        z = z.masked_fill(
                            (torch.rand(z.shape, generator=rng) < rate)
                            & (z > 1)
                            & (target == -100),
                            1,
                        )
                    r, heads = model(z)
                    ce = nn.functional.cross_entropy
                    loss = ce(r.transpose(1, 2), target) + sum(
                        ce(h, v, reduction="sum") / len(idx)
                        for h, v in zip(heads, t[idx].T, strict=True)
                    )
                    if training:
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    total += float(loss.detach()) * len(idx)
            metrics[k] = total / len(x)
        print(metrics, flush=True)
        history.append(metrics)
        if metrics["validation"] < best:
            best = metrics["validation"]
            selected = epoch
            torch.save(
                dict(kind=kind, vocab=vocab, state=model.state_dict(), roles=ROLES, heads=HEADS),
                dest,
            )
    report = dict(
        kind=kind,
        seed=613,
        threads=threads,
        counts=counts,
        parameters=sum(p.numel() for p in model.parameters()),
        supervision_sha256=digest.hexdigest(),
        checkpoint_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        selected=selected,
        history=history,
        seconds=time.monotonic() - start,
        torch=str(torch.__version__),
    )
    (OUT / (kind + ".json")).write_text(json.dumps(report, indent=2) + "\n")


def reflection(words):
    """Recognize explicit directional pairs. Leave unfamiliar wording to the model."""
    import re

    text = " ".join(words)
    if not set(words) & set(
        "mirror mirrored reflect reflected reflection copies copy opposite duplicate symmetric four quadrants pair".split()
    ):
        return (
            "none" if set(words) & {"single"} or "one only" in text or "only one" in text else None
        )
    if re.search(
        r"\b(?:both axes|both centerlines|four|all quadrants|both directions|across x and then y|across y and then x)\b",
        text,
    ):
        return "both"
    horizontal = bool(
        re.search(
            r"\b(?:left (?:to|and) right|right to left|opposite x signs|vertical centerline|(?:mirror|reflect) across (?:the )?y(?: axis)?)\b",
            text,
        )
    )
    vertical = bool(
        re.search(
            r"\b(?:top (?:to|and) bottom|bottom to top|opposite y signs|horizontal centerline|(?:mirror|reflect) across (?:the )?x(?: axis)?)\b",
            text,
        )
    )
    if horizontal and vertical:
        return "both"
    if horizontal:
        return "x"
    if vertical:
        return "y"
    if re.search(r"\b(?:single|one only|no copies|no reflection|only one)\b", text):
        return "none"
    return None


def check_rotation(words, m):
    """Refuse an explicitly reversed chain. Ambiguous axes require confirmation."""
    import re

    if g.units(m).count("angle") != 2:
        return False
    text = " ".join(words)
    axes = re.findall(
        r"\b(?:about|around|rotate|rotation|axis|along) (?:the )?(?:(?:fixed|global) )?([xy])\b|\b([xy]) (?:tilt|rotation|axis)\b",
        text,
    )
    axes = [a or b for a, b in axes]
    require(
        not set(words) & {"intrinsic", "moving"},
        "Only rotations about fixed global axes are supported.",
    )
    require(
        axes != ["y", "x"],
        "Only global X followed by global Y is supported. Reversing rotations changes the result.",
    )
    return axes != ["x", "y"]


class Parser(g.Parser):
    def __init__(self, checkpoint):
        require(
            checkpoint["roles"] == ROLES and checkpoint["heads"] == HEADS,
            "Incompatible frame checkpoint.",
        )
        self.kind = checkpoint["kind"]
        self.vocab = checkpoint["vocab"]
        self.net = network(self.kind, len(self.vocab) + 2)
        self.net.load_state_dict(checkpoint["state"])
        self.net.eval()

    def candidates(self, clauses, limit):
        x = nn.utils.rnn.pad_sequence([u.encode(w, self.vocab) for w, _ in clauses], True)
        require(x.shape[1] <= 512, "Shorten the description.")
        roles, tags = self.net(x)
        return self.decode_scores(clauses, limit, roles, tags)

    def decode_scores(self, clauses, limit, roles, tags, pointers=None, stock=None):
        """Shared geometry decoder. A design-level model may supply parent predictions."""
        rs = roles.log_softmax(-1).tolist()
        ts = [t.log_softmax(-1).tolist() for t in tags]
        eligible = [
            i
            for i, (w, m) in enumerate(clauses)
            if len(m) == 3 and "rightangle" not in w and set(g.units(m)) == {"length"}
        ]
        require(eligible, "Which three explicit dimensions define the plate?")
        if stock is None:
            stock = max(eligible, key=lambda i: ts[0][i][0] - max(ts[0][i][1:]))
        options = []
        questions = []
        trace = []
        for i, (words, m) in enumerate(clauses):
            index = i + int(i < stock)
            scores = [
                dict(zip(ROLES, rs[i][j], strict=True))
                for j, w in enumerate(words)
                if w in ("@", "#")
            ]
            heads = {
                k: dict(zip(v, t[i], strict=True))
                for (k, v), t in zip(HEADS.items(), ts, strict=True)
            }
            raw = {k: max(v, key=v.get) for k, v in heads.items()}
            explicit = reflection(words) if i != stock else None
            if check_rotation(words, m):
                questions.append(
                    f"Clause {i + 1}: are the two angles rotations about fixed X then fixed Y, in that order?"
                )
            if explicit is not None:
                heads["mirror"] = {explicit: heads["mirror"][explicit]}
                if raw["mirror"] != explicit:
                    questions.append(
                        f"Clause {i + 1}: please confirm the reflection direction and number of copies."
                    )
            pointer = (pointers or {}).get(i)
            relative = pointer is not None and pointer["selector"] not in ORD
            attached = (
                relative
                or any(w in ORD[:-1] for w in words)
                and bool(set(words) & {"feature", "boss", "parent"})
            )
            require(
                not (
                    set(words) & {"fifth", "sixth", "seventh", "eighth"}
                    and set(words) & {"feature", "boss", "parent"}
                ),
                "Specify a supported earlier parent or select it in structured input.",
            )
            attached = attached or (
                "previous" in words
                and ("feature" in words or "parent" in words or raw["kind"] in CHILD)
            )
            require(not attached or i != stock, "A dependent feature cannot define the plate.")
            heads["kind"] = {k: v for k, v in heads["kind"].items() if (k in CHILD) == attached}
            if attached:
                if relative:
                    parent, name = pointer["predicted"], pointer["selector"]
                    require(1 <= parent < index, "A parent must precede its child.")
                    questions.append(
                        f"Clause {i + 1}: bind the {name} boss to feature {parent} and retain that link after edits?"
                    )
                else:
                    parent, name = reference(words, index)
                    if pointer and pointer["predicted"] != parent:
                        questions.append(
                            f"Clause {i + 1}: confirm the written reference to feature {parent} over the predicted attachment."
                        )
                require(
                    explicit in (None, "none"),
                    "Child cuts inherit the reflections of their parent boss.",
                )
                for k, v in [("mirror", "none"), ("x_from", "center"), ("y_from", "center")]:
                    heads[k] = {v: heads[k][v]}
                if not relative and raw["parent"] != name:
                    questions.append(f"Clause {i + 1}: should this cut follow feature {parent}?")
            choices = u.ranked(words, scores, heads, i == stock, limit, g.units(m), g.ROLE_MAPS)
            if attached:
                choices = [(s, (tags | dict(parent=parent), r)) for s, (tags, r) in choices]
            options.append(choices)
            trace.append(
                dict(neural=raw, explicit_mirror=explicit, reference=name if attached else None)
            )
            if pointer:
                trace[-1]["pointer"] = pointer
        a = u.decode(clauses, options, limit)
        chosen = []
        features = iter(a["request"]["features"])
        start = 0
        for i, (words, m) in enumerate(clauses):
            f = dict(kind="plate") if i == stock else next(features)
            chosen.append(
                (
                    {k: f[k] for k in HEADS if k in f},
                    tuple(b["field"] for b in a["bindings"][start : start + len(m)]),
                )
            )
            start += len(m)
            if i != stock and trace[i]["neural"]["kind"] in CHILD and f["kind"] not in CHILD:
                questions.append(
                    f"Clause {i + 1}: should this feature attach to an earlier boss? If so, name the parent feature."
                )
            if i != stock and f["kind"] not in CHILD and trace[i]["explicit_mirror"] is None:
                if f["mirror"] != "none" or set(words) & {
                    "mirror",
                    "mirrored",
                    "reflect",
                    "reflected",
                    "copies",
                    "symmetric",
                    "pair",
                    "duplicate",
                }:
                    count = {"none": 1, "x": 2, "y": 2, "both": 4}[f["mirror"]]
                    questions.append(
                        f"Clause {i + 1}: should there be {count} instance(s), with reflection set to {f['mirror']}?"
                    )
        for i, choices in enumerate(options):
            base = next(s for s, c in choices if c == chosen[i])
            for score, c in choices:
                if score < base - 2:
                    break
                if c == chosen[i]:
                    continue
                try:
                    u.compile_graph(
                        u.assemble(clauses, chosen[:i] + [c] + chosen[i + 1 :])["request"]
                    )
                except ValueError:
                    continue
                questions.append(g.question(i + 1, chosen[i], c))
                break
        return dict(**a, trace=trace, encoder=self.kind), questions

    def inspect(self, prompt, limit=32, normalize=True):
        return super().inspect(prompt, limit, normalize) | dict(mode="frame")


def load(path=WEIGHTS):
    return Parser(torch.load(path, map_location="cpu", weights_only=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", choices=("cnn", "transformer"), default="transformer")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    train(args.encoder, threads=args.threads)
