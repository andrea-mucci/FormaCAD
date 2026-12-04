"""Train and compare read-only field suggestions from pinned historical CAD documentation."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import torch
from torch import nn

from . import human11 as old, human12_data as data
from .hybrid_native import require

ROOT = old.ROOT
WEIGHTS = ROOT / "weights/human12.pt"
OUT = ROOT / "results/gen12/human.json"
SEED = 121
EPOCHS = 10


def tokens(text):
    # Separate acronyms and camel case, e.g. XYZOffset -> XYZ Offset.
    return old.words(re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text))


def canonical(w):
    w = old.ALIASES.get(w, w)
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def dice(a, b):
    left, right = old.grams(a), old.grams(b)
    return 2 * len(left & right) / max(1, len(left) + len(right))


def evidence(text, key):
    """Reward agreement across all components of a name and proximity in the description."""
    q = list(map(canonical, tokens(text)))
    k = list(dict.fromkeys(map(canonical, tokens(key))))
    best = [max((dice(a, b) for b in q), default=0.0) for a in k]
    hits = [i for i, t in enumerate(q) if t in k]
    matched = set(k) & set(q)
    compact = len(matched) / max(1, hits[-1] - hits[0] + 1) if hits else 0.0
    return old.pair(text, key) + [
        sum(best) / len(k),
        min(best),
        max(best),
        len(matched) / len(k),
        compact,
        float(q[: len(k)] == k),
        float(q[-len(k) :] == k),
        float(len(matched) == len(k)),
        float(bool(q) and q[0] in k),
        int(bool(q) and q[-1] in k),
        max((1 / (i + 1) for i in hits), default=0.0),
    ]


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(old.BINS, 24, bias=False)
        self.field = nn.Linear(old.BINS, 24, bias=False)
        self.score = nn.Sequential(nn.Linear(42, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, q, k, features):
        aligned = self.query(q) * self.field(k)
        return self.score(torch.cat((aligned, features), dim=-1)).squeeze(-1)


def batch(rows):
    size = max(len(r["choices"]) for r in rows)
    q = []
    k = []
    lex = []
    offsets = []
    for i, row in enumerate(rows):
        for j, key in enumerate(row["choices"]):
            q.append(old.features(row["text"]))
            k.append(old.features(key))
            lex.append(evidence(row["text"], key))
            offsets.append(i * size + j)
    return torch.stack(q), torch.stack(k), torch.tensor(lex), torch.tensor(offsets), size


def train(rows):
    require(rows and all(r["project"] in data.TRAIN for r in rows), "Training projects only")
    torch.manual_seed(SEED)
    net = Ranker()
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    batches = []
    ordered = sorted(rows, key=lambda r: len(r["choices"]))
    for i in range(0, len(rows), 32):
        group = ordered[i : i + 32]
        target = torch.tensor([r["choices"].index(r["key"]) for r in group])
        batches.append((*batch(group), target))
    for _ in range(EPOCHS):
        for i in torch.randperm(len(batches)).tolist():
            q, k, features, offsets, size, target = batches[i]
            opt.zero_grad()
            scores = net(q, k, features)
            logits = scores.new_full((len(target) * size,), -torch.inf).scatter(0, offsets, scores)
            nn.functional.cross_entropy(logits.view(len(target), size), target).backward()
            opt.step()
    return net.eval()


def load(path=WEIGHTS):
    net = Ranker()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return net.eval()


@torch.inference_mode()
def ranking(net, text, choices):
    names = sorted(choices)
    require(
        len(set(names)) == len(names) >= 2 and all(old.words(k) for k in names),
        "Supply distinct fields",
    )
    q, k, features, _, _ = batch([dict(text=text, choices=names)])

    def ordered(scores):
        pairs = sorted(zip(names, scores.tolist(), strict=True), key=lambda p: -p[1])
        return [dict(field=k, score=round(v, 6)) for k, v in pairs]

    return dict(
        neural=ordered(net(q, k, features)),
        lexical=ordered(features[:, 0]),
        trigrams=ordered(features[:, 4]),
    )


def suggestions(net, text, graph):
    labels = {k: k for k in graph["parameters"]}
    for i, feature in enumerate(graph.get("features", []), 1):
        name = {"rectangle": "window"}.get(feature["kind"], feature["kind"])
        for role, key in feature.items():
            if (
                isinstance(key, str)
                and key in labels
                and role not in ("kind", "mirror", "x_from", "y_from")
            ):
                labels[key] += f" feature {i} {name} {role}"
    inverse = {v: k for k, v in labels.items()}
    result = ranking(net, text, list(inverse))
    for items in result.values():
        for row in items:
            row["label"] = row["field"]
            row["field"] = inverse[row["label"]]
    return result


def evaluate(rows, previous, base, net):
    scores = {}
    records = []
    for row in rows:
        item = {k: v for k, v in row.items() if k != "text"}
        item["text_sha256"] = sha256(row["text"].encode()).hexdigest()
        records.append(item)
        if row["project"] not in data.TEST:
            continue
        choices = row["choices"]
        for mode, text in (("full", row["text"]), ("masked", old.mask(row["text"], choices))):
            predictions = ranking(net, text, choices)
            predictions["gen11"] = old.ranking(previous, text, choices)["neural"]
            predictions["original_data"] = ranking(base, text, choices)["neural"]
            item[mode] = {}
            for method, pred in predictions.items():
                correct = pred[0]["field"] == row["key"]
                tied = pred[0]["score"] == pred[1]["score"]
                item[mode][method] = pred[0] | dict(correct=correct, tied=tied)
                stats = (
                    scores.setdefault(row["project"], {})
                    .setdefault(mode, {})
                    .setdefault(method, dict(n=0, correct=0, tied=0, unique_correct=0))
                )
                stats["n"] += 1
                stats["correct"] += int(correct)
                stats["tied"] += int(tied)
                stats["unique_correct"] += int(correct and not tied)
    return scores, records


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit(root, weights, verify=False):
    torch.set_num_threads(1)
    files = data.read(root)
    rows = list(data.split(files))
    original = set(json.loads(data.old.PINS.read_text()))
    train_rows = [r for r in rows if r["project"] in data.TRAIN]
    previous_rows = [r for r in train_rows if r["path"] in original]
    prior = set(
        data.old.normalized(r["text"])
        for r in data.old.split({p: files[p] for p in original})
        if r["project"] in data.old.TRAIN
    )
    overlap = sum(r["project"] == "JSCAD" and data.old.normalized(r["text"]) in prior for r in rows)
    require(not overlap, "New test text overlaps Gen-11 training")
    base = train(previous_rows)
    net = train(train_rows)
    if verify:
        released = load(weights)
        require(
            all(torch.equal(v, released.state_dict()[k]) for k, v in net.state_dict().items()),
            "Different weights",
        )
    scores, records = evaluate(rows, old.load(), base, net)
    edits = old.geometry(files, records)
    if not verify:
        old.checkpoint(net, weights)
    return dict(
        sources=data.SOURCES,
        pins_sha256=[digest(data.old.PINS), digest(data.PINS)],
        weights_sha256=digest(weights),
        gen11_sha256=digest(old.WEIGHTS),
        seed=SEED,
        epochs=EPOCHS,
        parameters=sum(p.numel() for p in net.parameters()),
        counts=dict(Counter(r["project"] for r in rows)),
        training=list(data.TRAIN),
        original_training=len(previous_rows),
        evaluation=scores,
        geometry=edits,
        rows=records,
    )


def verify_report(actual, expected):
    """Require identical outcomes. A passing geometric comparison can replace byte equality."""
    if actual == expected:
        return "Exact report match"

    def proof(row):
        edit = row.get("edit", {})
        if edit.get("status") == "rebuilt":
            require(
                edit["agreement"] in ("identical_brep", "pass"), "Unverified reference geometry"
            )
            return row | {"edit": edit | {"agreement": "verified"}}
        return row

    require(
        {k: v for k, v in actual.items() if k != "rows"}
        == {k: v for k, v in expected.items() if k != "rows"},
        "Different historical totals or provenance",
    )
    changed = []
    for index, (a, b) in enumerate(zip(actual["rows"], expected["rows"], strict=True)):
        if a != b:
            require(proof(a) == proof(b), f"Different historical record {index} in {a['path']}")
            changed.append(index)
    return f"Same verified results. OCCT equivalence proof changed for rows {changed}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("fit", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--sources", type=Path)
        cmd.add_argument("--weights", type=Path, required=name == "fit", default=WEIGHTS)
        cmd.add_argument("--report", type=Path, required=name == "fit", default=OUT)
    rank = sub.add_parser("rank")
    rank.add_argument("design", type=Path)
    rank.add_argument("description")
    rank.add_argument("--weights", type=Path, default=WEIGHTS)
    a = p.parse_args()
    try:
        if a.action == "rank":
            graph = (
                old.import_cq.extract(a.design)
                if a.design.suffix == ".py"
                else json.loads(a.design.read_text())
            )
            require(
                a.description.strip() and len(a.description) <= 512,
                "Give a short field description",
            )
            print(
                json.dumps(
                    dict(
                        review_required=True,
                        rankings=suggestions(load(a.weights), a.description, graph),
                    ),
                    indent=2,
                )
            )
            return
        verify = a.action == "verify"
        if not verify:
            require(
                not a.weights.exists() and not a.report.exists() and a.weights != a.report,
                "Use new output paths",
            )
        report = fit(a.sources, a.weights, verify)
        if verify:
            print(verify_report(report, json.loads(a.report.read_text())), file=sys.stderr)
        else:
            a.report.write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
