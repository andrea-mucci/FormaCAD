"""Fit an OCCT edit-risk scorer and compare discovery under a one-rebuild budget."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch
from . import feedback6 as f, feedback6_data as data
from .hybrid_native import require

SEED = 611


def load_data(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    train, test = [], []
    for row, (i, held) in zip(rows, data.tasks(), strict=True):
        require(
            row["split"] == ("grid_test" if held else "line_train")
            and row["index"] == i
            and row["request"] == data.design(i, held),
            "Changed geometry or family assignment",
        )
        r = row["request"]
        require([t["edit"] for t in row["trials"]] == list(f.trials(r)), "Changed trials")
        features = [f.vector(r, t["edit"]) for t in row["trials"]]
        labels = [int(t["outcome"] != "pass") for t in row["trials"]]
        (test if held else train).append((row, features, labels))
    return train, test


def fit(train, dim=f.DIM, shuffle=False):
    torch.manual_seed(SEED)
    model = f.network(dim)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    x = torch.tensor([v[:dim] for _, xs, _ in train for v in xs])
    y = torch.tensor([v for _, _, ys in train for v in ys], dtype=torch.float32)
    if shuffle:
        y = y[torch.randperm(len(y))]
    loss = torch.nn.BCEWithLogitsLoss()
    for _ in range(450):
        opt.zero_grad()
        loss(model(x).flatten(), y).backward()
        opt.step()
    return model.eval()


def counts(rows):
    outcomes = Counter(t["outcome"] for r, _, _ in rows for t in r["trials"])
    return dict(
        designs=len(rows),
        edits=outcomes.total(),
        outcomes=dict(outcomes),
        with_failure=sum(any(y) for _, _, y in rows),
    )


def evaluate(train, test, model):
    ablated = fit(train, f.BASIC)
    shuffled = fit(train, shuffle=True)
    rows = []
    stats = {}
    for row, x, y in test:
        margins = [-min(v[f.BASIC :]) for v in x]
        scores = dict(
            learned=f.risks(model, x),
            without_margins=f.risks(ablated, [v[: f.BASIC] for v in x]),
            shuffled_labels=f.risks(shuffled, x),
            clearance=margins,
        )
        results = {}
        for name, values in scores.items():
            top = max(range(len(values)), key=values.__getitem__)
            flags = [v >= (0.0 if name == "clearance" else 0.5) for v in values]
            s = stats.setdefault(name, Counter(tp=0, tn=0, fp=0, fn=0, discovered=0))
            for pred, actual in zip(flags, y, strict=True):
                s[("t" if pred == actual else "f") + ("p" if pred else "n")] += 1
            s["discovered"] += y[top]
            results[name] = dict(
                trial=top, failed=bool(y[top]), scores=[round(v, 5) for v in values]
            )
        rows.append(dict(index=row["index"], methods=results))
    return dict(
        train=counts(train),
        grid_test=counts(test),
        methods=stats,
        random_expected_discoveries=round(sum(sum(y) / len(y) for _, _, y in test), 3),
        width_only_discoveries=sum(y[0] for _, _, y in test),
        rows=rows,
    )


def run(path, weights, out, verify):
    torch.set_num_threads(1)
    train, test = load_data(path)
    fitted = fit(train)
    if verify:
        model = f.load(weights)
        require(
            all(
                torch.allclose(v, model.state_dict()[k], rtol=1e-5, atol=1e-7)
                for k, v in fitted.state_dict().items()
            ),
            "Refit differs",
        )
    else:
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(version=1, state=fitted.state_dict()), weights)
        model = fitted
    result = dict(
        seed=SEED,
        parameters=sum(p.numel() for p in model.parameters()),
        data_sha256=sha256(path.read_bytes()).hexdigest(),
        weights_sha256=sha256(weights.read_bytes()).hexdigest(),
        **evaluate(train, test, model),
    )
    if verify:
        require(result == json.loads(out.read_text()), "Evaluation differs")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--weights", type=Path, default=f.WEIGHTS)
    p.add_argument("--output", type=Path, default=f.ROOT / "results/gen6/feedback6.json")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.data, a.weights, a.output, a.verify)
