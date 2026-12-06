"""One shared neural encoder for mixed editable plate designs."""

import hashlib
import itertools
import json
import math
import re
import time
from decimal import Decimal
from pathlib import Path
import torch
from torch import nn
from .seat import MARK, ANGLE, UNITS
from .unified_geometry import SIZES, ANCHORS, compile_graph
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/unified.pt"
STOCK = ("width", "depth", "thickness")
LEGACY = ("hole", "slot_x", "slot_y", "pocket", "boss", "counterbore", "countersink", "square")
ROLES = sorted(set(STOCK + ("x", "y") + sum((SIZES[k] for k in LEGACY), ())))
HEADS = dict(
    kind=("plate", *LEGACY),
    x_from=ANCHORS["x"],
    y_from=ANCHORS["y"],
    mirror=("none", "x", "y", "both"),
)


def parse(prompt):
    require(
        isinstance(prompt, str) and 1 <= len(prompt) <= 6000 and not set("@#") & set(prompt),
        "Use plain text with explicit units.",
    )
    result = []
    for raw in re.split(r";|\.(?!\d)", prompt.strip().removesuffix(".")):
        mentions = []

        def replace(m):
            if m[3]:
                mentions.append((m[0], None))
                return " # "
            v = Decimal(m[1]) * UNITS[m[2].lower()]
            require(
                abs(v) <= 1000 and Decimal(str(float(v))) == v,
                "Length outside precision or size limits.",
            )
            mentions.append((m[0], float(v)))
            return " @ "

        require(
            len(ANGLE.findall(raw)) <= 1 and not re.search(r"[-+]\s+\d", raw),
            "Invalid angle or detached sign.",
        )
        s = MARK.sub(replace, ANGLE.sub(" rightangle ", raw.lower()))
        require(
            not re.search(r"[^a-z@#\s,:=()\-]", s),
            "Use signed decimal mm, cm or in. Only 90 degree angles are supported.",
        )
        words = re.findall("[a-z]+|[@#,]", s)
        require(
            not set(words)
            & set("not without except threaded tilted radians subtract negative minus".split()),
            "Unsupported instruction.",
        )
        require(
            3 <= len(mentions) <= 5 and len(words) <= 100,
            "Use one clause per operation with 3 to 5 measurements or explicit links.",
        )
        result.append((words, mentions))
    require(2 <= len(result) <= 17, "Supply plate dimensions and one or more features.")
    return result


def fields(kind, angle):
    if angle and kind != "countersink":
        return ()
    if kind == "plate":
        return STOCK
    return ("x", "y") + SIZES[kind] + (("recess",) if kind == "countersink" and not angle else ())


def assemble(clauses, choices):
    p, features, bindings = {}, [], []
    require(sum(tags["kind"] == "plate" for tags, _ in choices) == 1, "Expected exactly one plate.")
    for (words, mentions), (tags, roles) in zip(clauses, choices, strict=True):
        i = 0 if tags["kind"] == "plate" else len(features) + 1
        f = dict(tags)
        require(
            sorted(roles) == sorted(fields(f["kind"], "rightangle" in words)),
            "Invalid operation signature.",
        )
        for (source, value), role in zip(mentions, roles, strict=True):
            if value is None:
                require(
                    i and features and role in features[-1],
                    "Link needs the same field on the preceding feature.",
                )
                name = features[-1][role]
            else:
                name = f"f{i}_{role}" if i else role
                p[name] = value
            f[role] = name
            bindings.append(dict(parameter=name, source=source, field=role))
        if i:
            features.append(f)
    return dict(request=dict(parameters=p, features=features, edits=[]), bindings=bindings)


def labels(row):
    clauses = parse(row["prompt"])
    offset = 0
    choices = []
    examples = []
    for (words, m), f in zip(
        clauses, [dict(kind="plate"), *row["request"]["features"]], strict=True
    ):
        roles = row["roles"][offset : offset + len(m)]
        offset += len(m)
        choices.append(({k: f[k] for k in HEADS if k in f}, roles))
        it = iter(roles)
        examples.append(
            (
                words,
                [ROLES.index(next(it)) if w in ("@", "#") else -100 for w in words],
                [v.index(f[k]) if k in f else -100 for k, v in HEADS.items()],
            )
        )
    a = assemble(clauses, choices)
    require(
        offset == len(row["roles"])
        and a["request"] == row["request"] | dict(edits=[])
        and [b["parameter"] for b in a["bindings"]] == row["bindings"],
        "Misaligned supervision " + row["id"],
    )
    return examples


class Net(nn.Module):
    def __init__(self, n, roles=ROLES, heads=HEADS):
        super().__init__()
        self.emb = nn.Embedding(n, 48, padding_idx=0)
        self.blocks = nn.ModuleList(nn.Conv1d(48, 48, 5, padding=2) for _ in range(3))
        self.splits = list(map(len, heads.values()))
        self.role = nn.Linear(48, len(roles))
        self.tags = nn.Linear(48, sum(self.splits))

    def features(self, x):
        mask = x.ne(0).unsqueeze(1)
        h = self.emb(x).transpose(1, 2)
        for layer in self.blocks:
            h = (h + torch.relu(layer(h))) * mask
        return h.transpose(1, 2), h.masked_fill(~mask, -torch.inf).amax(2)

    def forward(self, x):
        tokens, pooled = self.features(x)
        return self.role(tokens), self.tags(pooled).split(self.splits, 1)


def encode(words, vocab):
    return torch.tensor([vocab.get(w, 1) for w in words])


def train(epochs=14):
    from .unified_data import data

    start = time.monotonic()
    torch.manual_seed(472)
    torch.set_num_threads(3)
    sets = {"train": [], "validation": []}
    digest = hashlib.sha256()
    for row in data():
        if row["split"] not in sets:
            continue
        digest.update(json.dumps(row, sort_keys=True).encode())
        sets[row["split"]].extend(labels(row))
    from .unified_replay import replay

    extra = list(replay())
    replay_digest = hashlib.sha256(json.dumps(extra, sort_keys=True).encode()).hexdigest()
    sets["train"].extend(extra)
    vocab = {w: i + 2 for i, w in enumerate(sorted({w for ws, _, _ in sets["train"] for w in ws}))}
    net = Net(len(vocab) + 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    pad = nn.utils.rnn.pad_sequence
    for k, rows in sets.items():
        sets[k] = (
            pad([encode(w, vocab) for w, _, _ in rows], True),
            pad([torch.tensor(y) for _, y, _ in rows], True, -100),
            torch.tensor([t for _, _, t in rows]),
        )
    history = []
    best = math.inf
    for epoch in range(1, epochs + 1):
        metrics = dict(epoch=epoch)
        for k, (x, y, t) in sets.items():
            training = k == "train"
            net.train(training)
            total = 0.0
            with torch.set_grad_enabled(training):
                for idx in torch.randperm(len(x)).split(192):
                    z = x[idx]
                    if training:
                        z = z.masked_fill(
                            (torch.rand(z.shape) < 0.025) & (z > 1) & (y[idx] == -100), 1
                        )
                    r, heads = net(z)
                    ce = nn.functional.cross_entropy
                    loss = ce(r.transpose(1, 2), y[idx]) + sum(
                        ce(h, target, reduction="sum") / len(idx)
                        for h, target in zip(heads, t[idx].T, strict=True)
                    )
                    if training:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    total += float(loss.detach()) * len(idx)
            metrics[k] = total / len(x)
        history.append(metrics)
        print(metrics, flush=True)
        if metrics["validation"] < best:
            best = metrics["validation"]
            selected = epoch
            WEIGHTS.parent.mkdir(exist_ok=True)
            torch.save(
                dict(
                    vocab=vocab,
                    state=net.state_dict(),
                    roles=ROLES,
                    heads=HEADS,
                    flexible_plate=True,
                ),
                WEIGHTS,
            )
    report = dict(
        seed=472,
        replay_clauses=len(extra),
        replay_sha256=replay_digest,
        parameters=sum(p.numel() for p in net.parameters()),
        clauses={k: len(v[0]) for k, v in sets.items()},
        train_validation_sha256=digest.hexdigest(),
        checkpoint_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        selected=selected,
        history=history,
        seconds=time.monotonic() - start,
        torch=str(torch.__version__),
    )
    dest = ROOT / "results/unified/model.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")


def ranked(words, role_scores, tag_scores, stock, limit, units=None, role_maps=None):
    """Top additive log scores. Pruning to K per independent factor preserves top K."""
    import heapq

    def top(items):
        return heapq.nlargest(limit, items, key=lambda item: item[0])

    candidates = []
    for kind, score in tag_scores["kind"].items():
        signature = fields(kind, "rightangle" in words)
        if (kind == "plate") != stock or len(signature) != len(role_scores):
            continue
        mapping = (role_maps or {}).get(kind, {})
        for roles in itertools.permutations(signature):
            if units is not None and any(
                unit != "link" and (role in ("angle", "tilt")) != (unit == "angle")
                for role, unit in zip(roles, units, strict=True)
            ):
                continue
            if kind == "compound" and (
                units is None
                or units.count("angle") != 2
                or roles.index("angle") > roles.index("tilt")
            ):
                continue
            candidates.append(
                (
                    score
                    + sum(s[mapping.get(r, r)] for s, r in zip(role_scores, roles, strict=True)),
                    (dict(kind=kind), roles),
                )
            )
    candidates = top(candidates)
    if not stock:
        for k in ("x_from", "y_from", "mirror"):
            candidates = top(
                (s + v, (tags | {k: label}, roles))
                for s, (tags, roles) in candidates
                for label, v in tag_scores[k].items()
            )
    require(candidates, "No supported operation has these fields or angle.")
    return candidates


def decode(clauses, options, limit=32):
    import heapq

    beam = [(0.0, [])]
    for choices in options:
        beam = heapq.nlargest(
            limit,
            ((s + v, path + [c]) for s, path in beam for v, c in choices),
            key=lambda pair: pair[0],
        )
    errors = []
    first = None
    for i, (score, path) in enumerate(beam):
        try:
            a = assemble(clauses, path)
            if i == 0:
                first = a
            compile_graph(a["request"])
        except ValueError as exc:
            errors.append(str(exc))
            continue
        changes = [
            f"Clause {j}: {old} → {new}"
            for j, (old, new) in enumerate(zip(beam[0][1], path, strict=True), 1)
            if old != new
        ]
        n = sum(len(m) + (4 if j else 1) for j, (_, m) in enumerate(clauses))
        return dict(
            **a,
            score=math.exp(score / n),
            rank=i + 1,
            repairs=([errors[0]] + changes if i else []),
            original=first if i else None,
            rejected=errors,
        )
    raise ValueError(
        f"No feasible interpretation in {len(beam)} candidates. "
        + (errors[0] if errors else "Check dimensions.")
    )


class Parser:
    def __init__(self, checkpoint):
        require(
            checkpoint["roles"] == ROLES and checkpoint["heads"] == HEADS,
            "Incompatible checkpoint.",
        )
        self.flexible_plate = checkpoint.get("flexible_plate", False)
        self.vocab = checkpoint["vocab"]
        self.net = Net(len(self.vocab) + 2)
        self.net.load_state_dict(checkpoint["state"])
        self.net.eval()

    @torch.inference_mode()
    def inspect(self, prompt, limit=32):
        clauses = parse(prompt)
        x = nn.utils.rnn.pad_sequence([encode(w, self.vocab) for w, _ in clauses], True)
        roles, tags = self.net(x)
        rs = roles.log_softmax(-1).tolist()
        ts = [t.log_softmax(-1).tolist() for t in tags]
        stock = 0
        if self.flexible_plate:
            eligible = [
                i
                for i, (w, m) in enumerate(clauses)
                if len(m) == 3 and "rightangle" not in w and "#" not in w
            ]
            require(eligible, "Expected a plate with three explicit dimensions.")
            stock = max(eligible, key=lambda i: ts[0][i][0] - max(ts[0][i][1:]))
        options = []
        for i, (words, _) in enumerate(clauses):
            scores = [
                dict(zip(ROLES, rs[i][j], strict=True))
                for j, w in enumerate(words)
                if w in ("@", "#")
            ]
            heads = {
                k: dict(zip(v, t[i], strict=True))
                for (k, v), t in zip(HEADS.items(), ts, strict=True)
            }
            options.append(ranked(words, scores, heads, i == stock, limit))
        result = decode(clauses, options, limit)
        warnings = ["Check every operation, anchor, reflection and shared dimension before export."]
        unknown = sorted({w for words, _ in clauses for w in words if w not in self.vocab})
        if unknown:
            warnings.append("Unfamiliar words: " + ", ".join(unknown))
        if result["repairs"]:
            warnings.append("Geometry checks changed the interpretation. Verify every change.")
        if result["score"] < 0.85:
            warnings.append("Weak model scores. Rephrase if the interpretation is unclear.")
        return dict(
            prompt=prompt, mode="unified", review_required=True, warnings=warnings, **result
        )


def load(path=WEIGHTS):
    return Parser(torch.load(path, map_location="cpu", weights_only=True))


if __name__ == "__main__":
    train()
