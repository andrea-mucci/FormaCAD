"""Rank named CAD parameters using historical descriptions. Read-only suggestions."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import blake2b, sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch
from torch import nn

from . import human11_data as data, import_cq
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/human11.pt"
OUT = ROOT / "results/gen11/human.json"
BINS = 2048
SEED = 111
EPOCHS = 20
ALIASES = {
    "r": "radius",
    "d": "diameter",
    "dia": "diameter",
    "h": "height",
    "w": "width",
    "l": "length",
    "t": "thickness",
    "x": "x",
    "y": "y",
    "z": "z",
    "len": "length",
    "ang": "angle",
    "dist": "distance",
    "rad": "radius",
    "cbore": "counterbore",
    "recess": "depth",
}


def words(text):
    return re.findall("[a-z]+|[0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())


def expanded(name):
    return {v for w in words(name) for v in (w, ALIASES.get(w, w))}


def mask(text, choices):
    drop = set().union(*(expanded(k) for k in choices))
    return " ".join(w for w in words(text) if w not in drop)


def grams(w):
    t = "^" + w + "$"
    return {t[i : i + 3] for i in range(len(t) - 2)}


@lru_cache(maxsize=8192)
def features(text):
    tokens = words(text)
    v = torch.zeros(BINS)
    for t in tokens:
        for g in sorted(grams(t) | {"=" + t}):
            i = int.from_bytes(blake2b(g.encode(), digest_size=2).digest(), "little") % BINS
            v[i] += 1
    return nn.functional.normalize(v, dim=0)


def pair(text, key):
    query = words(text)
    name = words(key)
    alias = [ALIASES.get(w, w) for w in name]
    matches = [i for i, w in enumerate(query) if w in name or w in alias]
    hits = sum(a in query or b in query for a, b in zip(name, alias))
    q = set().union(*(grams(w) for w in query))
    k = set().union(*(grams(w) for w in name))
    return [
        hits / len(name),
        hits,
        len(set(name) & set(query)) / len(name),
        len(q & k) / max(len(k), 1),
        len(q & k) / max(len(q | k), 1),
        1 / (1 + min(matches)) if matches else 0,
        1 / len(name),
    ]


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(BINS, 24, bias=False)
        self.field = nn.Linear(BINS, 24, bias=False)
        self.score = nn.Sequential(nn.Linear(31, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, q, k, lex):
        aligned = self.query(q)[:, None, :] * self.field(k)
        return self.score(torch.cat([aligned, lex], -1)).squeeze(-1)


def batch(rows):
    n = max(len(r["choices"]) for r in rows)
    q = torch.stack([features(r["text"]) for r in rows])
    names = torch.zeros(len(rows), n, BINS)
    lex = torch.zeros(len(rows), n, 7)
    valid = torch.zeros(len(rows), n, dtype=torch.bool)
    for i, row in enumerate(rows):
        for j, key in enumerate(row["choices"]):
            names[i, j] = features(key)
            lex[i, j] = torch.tensor(pair(row["text"], key))
            valid[i, j] = True
    return q, names, lex, valid


def train(rows):
    require(rows and all(r["project"] in data.TRAIN for r in rows), "Training projects only")
    torch.manual_seed(SEED)
    net = Ranker()
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    # Bucket by candidate count to avoid padding the full corpus to its maximum.
    ordered = sorted(rows, key=lambda r: len(r["choices"]))
    batches = []
    for i in range(0, len(rows), 24):
        group = ordered[i : i + 24]
        labels = torch.tensor([r["choices"].index(r["key"]) for r in group])
        batches.append((*batch(group), labels))
    for _ in range(EPOCHS):
        for i in torch.randperm(len(batches)).tolist():
            q, k, lex, valid, target = batches[i]
            opt.zero_grad()
            logits = net(q, k, lex).masked_fill(~valid, -torch.inf)
            nn.functional.cross_entropy(logits, target).backward()
            opt.step()
    return net.eval()


@torch.inference_mode()
def ranking(net, text, choices):
    require(
        len(choices) >= 2 and all(words(k) for k in choices), "Supply at least two named fields"
    )
    names = sorted(choices)
    q, k, lex, _ = batch([dict(text=text, choices=names)])
    scores = net(q, k, lex)[0]

    def ordered(v):
        result = sorted(zip(names, v.tolist()), key=lambda x: -x[1])
        return [dict(field=k, score=round(s, 6)) for k, s in result]

    return dict(
        neural=ordered(scores), lexical=ordered(lex[0, :, 0]), trigrams=ordered(lex[0, :, 4])
    )


def suggestions(net, text, graph):
    """Add visible feature names when ranking independent fields on reviewed plates."""
    labels = {key: key for key in graph["parameters"]}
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
    for choices in result.values():
        for row in choices:
            row["label"] = row["field"]
            row["field"] = inverse[row["label"]]
    return result


def evaluate(net, baseline, rows):
    scores = {}
    records = []
    for r in rows:
        item = {k: v for k, v in r.items() if k != "text"}
        item["text_sha256"] = sha256(r["text"].encode()).hexdigest()
        if r["project"] in data.TEST:
            for mode, text in (("full", r["text"]), ("masked", mask(r["text"], r["choices"]))):
                item[mode] = {}
                predictions = ranking(net, text, r["choices"])
                predictions["names_only"] = ranking(baseline, text, r["choices"])["neural"]
                for method, pred in predictions.items():
                    correct = pred[0]["field"] == r["key"]
                    tie = pred[0]["score"] == pred[1]["score"]
                    item[mode][method] = pred[0] | dict(correct=correct, tied=tie)
                    stats = (
                        scores.setdefault(r["project"], {})
                        .setdefault(mode, {})
                        .setdefault(method, dict(n=0, correct=0, tied=0, unique_correct=0))
                    )
                    stats["n"] += 1
                    stats["correct"] += int(correct)
                    stats["tied"] += int(tie)
                    stats["unique_correct"] += int(correct and not tie)
        records.append(item)
    return scores, records


def compare(a, b):
    """Identical OCCT BREP streams prove equality even on expensive coincident splines."""
    from .design import compare_shapes, metrics
    from .geometry import MM, REL_VOLUME

    ma, mb = metrics(a), metrics(b)
    va, vb = ma["volume_mm3"], mb["volume_mm3"]
    if abs(va - vb) > REL_VOLUME * max(va, vb) or any(
        abs(x - y) > MM for x, y in zip(ma["bounds_mm"], mb["bounds_mm"], strict=True)
    ):
        return "different_metrics"

    def brep(shape):
        stream = BytesIO()
        shape.exportBrep(stream)
        require(stream.tell() > 0, "Empty BREP")
        return stream.getvalue()

    if brep(a) == brep(b):
        return "identical_brep"
    return compare_shapes(a, b)["status"]


def geometry(files, records):
    """Change the literal in the pinned example, compare with an edit via the imported graph."""
    from .design import build

    totals = Counter()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "input.py"
        for r in records:
            if r["project"] != "cadquery":
                continue
            text = files[r["path"]]
            path.write_text(text)
            graph = import_cq.extract(path)
            key = r["key"]
            params = graph["parameters"]
            if key not in params:
                r["edit"] = dict(status="fixed_or_not_imported")
                totals["unavailable"] += 1
                continue
            node = next(
                n
                for n in ast.parse(text).body
                if isinstance(n, ast.Assign) and n.lineno == r["line"]
            )
            literal = node.value
            require(
                literal.value == params[key] and literal.lineno == literal.end_lineno,
                "Wrong source binding",
            )
            value = round(float(literal.value) * 1.02, 8)
            lines = text.splitlines(keepends=True)
            i = literal.lineno - 1
            lines[i] = (
                lines[i][: literal.col_offset] + repr(value) + lines[i][literal.end_col_offset :]
            )
            path.write_text("".join(lines))
            ref = build(import_cq.extract(path))[0]
            nominal = build(graph)[0]
            expected = build(graph, {key: value})[0]
            agreement = compare(ref, expected)
            require(
                agreement in ("identical_brep", "pass"), "Literal edit disagrees with named edit"
            )
            difference = compare(ref, nominal)
            changed = difference in ("different_metrics", "fail")
            totals["rebuilt"] += 1
            totals["changed"] += int(changed)
            trial = dict(
                status="rebuilt",
                value=value,
                changed=changed,
                agreement=agreement,
                difference=difference,
            )
            for method in r["full"]:
                chosen = r["full"][method]["field"]
                try:
                    same = chosen == key or (
                        chosen in params
                        and compare(ref, build(graph, {chosen: value})[0])
                        in ("identical_brep", "pass")
                    )
                except (ValueError, RuntimeError, ArithmeticError):
                    same = False
                exact = chosen == key and same and changed
                trial[method] = dict(same_shape=same, exact_edit=exact)
                totals[method + "_exact"] += int(exact)
            r["edit"] = trial
    return dict(totals)


def checkpoint(net, path):
    torch.save(dict(state=net.state_dict()), path)


def load(path=WEIGHTS):
    net = Ranker()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return net.eval()


def fit(root, weights, verify=False):
    torch.set_num_threads(1)
    pins = json.loads(data.PINS.read_text())
    with ThreadPoolExecutor(4) as pool:
        files = dict(zip(pins, pool.map(lambda p: data.fetch(p, pins[p], root), pins), strict=True))
    rows = data.split(files)
    net = train([r for r in rows if r["project"] in data.TRAIN])
    if verify:
        released = load(weights)
        require(
            all(torch.equal(v, released.state_dict()[k]) for k, v in net.state_dict().items()),
            "Different fitted parameters",
        )
    baseline = train(
        [r | dict(text=" ".join(words(r["key"]))) for r in rows if r["project"] in data.TRAIN]
    )
    scores, records = evaluate(net, baseline, rows)
    edits = geometry(files, records)
    if not verify:
        checkpoint(net, weights)
    return dict(
        sources=data.SOURCES,
        pins_sha256=sha256(data.PINS.read_bytes()).hexdigest(),
        weights_sha256=sha256(weights.read_bytes()).hexdigest(),
        seed=SEED,
        epochs=EPOCHS,
        parameters=sum(p.numel() for p in net.parameters()),
        counts=dict(Counter(r["project"] for r in rows)),
        training=list(data.TRAIN),
        evaluation=scores,
        geometry=edits,
        rows=records,
    )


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
                import_cq.extract(a.design)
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
            require(json.loads(a.report.read_text()) == report, "Different historical report")
        else:
            a.report.write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
