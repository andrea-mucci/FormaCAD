"""CPU-only compound feature study. No CAD edits. Output is restricted to aggregates."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from formacad.data import compound_examples as data
from formacad.eval import report
from formacad.eval.baselines import RUNGS, risk_curve
from formacad.models import cut_recognition as model
from formacad.data.private_io import private_output

SEEDS = (4601, 4602)
LABELS = (
    "a · Modal training signature",
    "b · Footprint radius and rear mask",
    "c · Nearest training regions",
    "d · Depth solver",
    "e · Raw network on detected regions",
    "f · After solver with learned tie-break",
)
EPOCHS = 40


def split_rows(root, split):
    for index in range(data.COUNTS[split]):
        program, obs = data.load(root, split, index)
        yield model.regions(obs), data.signature(program)


def supervised(root, split):
    if split not in ("train", "validation"):
        raise ValueError("test excluded from fitting")
    # No oracle cropping. Unmatched counts cannot supervise a position-wise loss.
    rows = [
        (model.padded(tokens), list(target) + [-100] * (model.LIMIT - len(target)))
        for tokens, target in split_rows(root, split)
        if len(tokens) == len(target)
    ]
    features, labels = zip(*rows, strict=True)
    return torch.stack(features), torch.tensor(labels)


def loss(net, x, y):
    return functional.cross_entropy(net(x).transpose(1, 2), y)


def fit(train, validation, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    net = model.CutEncoder()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = None
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(len(train[0])).split(32):
            optimizer.zero_grad(set_to_none=True)
            loss(net, train[0][ids], train[1][ids]).backward()
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            score = float(loss(net, *validation))
        if not np.isfinite(score):
            raise ValueError("nonfinite validation score")
        if best is None or score < best["validation_loss"]:
            best = dict(
                seed=seed,
                epoch=epoch + 1,
                validation_loss=score,
                parameters=sum(p.numel() for p in net.parameters()),
                weights={k: v.clone() for k, v in net.state_dict().items()},
            )
    return best


class Controls:
    def __init__(self, train, signatures):
        self.constant = Counter(signatures).most_common(1)[0][0]
        x, y = (item.numpy() for item in train)
        self.x = x[y >= 0]
        self.y = y[y >= 0]
        self.scale = np.maximum(self.x.std(0), 1e-6)
        self.threshold = np.mean(
            [np.median(self.x[(self.y >= 2) == flag, 0]) for flag in (False, True)]
        )

    def predict(self, tokens, nets):
        fixed = (self.constant, 0.0)
        if not 1 <= len(tokens) <= model.LIMIT:
            return [dict(dict.fromkeys(RUNGS), median=fixed) for _ in nets]
        # Physical radius from component area, plus rear dropout as a through indicator.
        box = tuple(int(row[2] > 0.22) + 2 * int(row[0] > self.threshold) for row in tokens)
        margin = float(np.min(np.abs(tokens[:, [2, 0]] - [0.22, self.threshold])))
        distance = np.linalg.norm((tokens[:, None, :] - self.x) / self.scale, axis=2)
        nearest = tuple(self.y[distance.argmin(1)].tolist())
        controls = dict(
            median=fixed,
            box=(box, margin),
            nearest=(nearest, -float(distance.min(1).max())),
            solver=model.solve(tokens),
        )
        rows = []
        for net in nets:
            raw = model.predict(net, tokens)
            rows.append(dict(**controls, network=raw, network_solver=model.solve(tokens, raw[0])))
        return rows


def evaluate(cases):
    if not cases or any(
        len(pair) != len(SEEDS)
        or any(set(row) != set(RUNGS) for row in pair)
        or any(pair[0][k] != pair[1][k] for k in RUNGS[:4])
        for _, pair in cases
    ):
        raise ValueError("incomplete paired evaluation")
    paired = {}
    result = {}
    for key in RUNGS:
        width = 1 if key in RUNGS[:4] else len(SEEDS)
        correct = []
        scores = []
        genus = 0
        for truth, pair in cases:
            flags = []
            for row in pair[:width]:
                outcome = row[key]
                flags.append(outcome is not None and outcome[0] == truth)
                if outcome is not None:
                    scores.append((outcome[1], flags[-1]))
                    genus += sum(v % 2 for v in truth) == sum(v % 2 for v in outcome[0])
            correct.append(flags)
        paired[key] = np.mean(correct, axis=1)
        attempts = len(cases) * width
        result[key] = dict(
            attempts=attempts,
            missing=attempts - len(scores),
            exact=int(np.sum(correct)),
            genus=genus,
            per_fit=np.sum(correct, axis=0).tolist(),
            curve=risk_curve([s for s, _ in scores], [ok for _, ok in scores], attempts),
        )
    ids = np.random.default_rng(4603).integers(len(cases), size=(10000, len(cases)))
    differences = {}
    for key in ("network", "network_solver"):
        differences[key] = {}
        for other in ("box", "nearest", "solver"):
            delta = paired[key] - paired[other]
            low, high = np.percentile(delta[ids].mean(1), [2.5, 97.5])
            differences[key][other] = dict(
                mean=float(delta.mean()), low=float(low), high=float(high)
            )
    return dict(designs=len(cases), rungs=result, paired_delta=differences)


def run(root, output, *, verify=False):
    if not verify:
        private_output(output)
    torch.set_num_threads(1)
    release = data.verify(root)
    train, validation = (supervised(root, k) for k in ("train", "validation"))
    controls = Controls(
        train, [data.signature(data.recipe("train", i)) for i in range(data.COUNTS["train"])]
    )
    fits = []
    nets = []
    for seed in SEEDS:
        path = output / f"{seed}.pt"
        if not verify:
            state = fit(train, validation, seed)
            torch.save(dict(state, release=release), path)
        net, restored = model.restore(path, seed, release)
        fits.append(restored)
        nets.append(net)
    cases = [(truth, controls.predict(tokens, nets)) for tokens, truth in split_rows(root, "test")]
    summary = dict(
        evaluate(cases),
        fits=fits,
        counts=data.COUNTS,
        supervised=[len(train[0]), len(validation[0])],
        by_count={n: evaluate([case for case in cases if len(case[0]) == n]) for n in (2, 3)},
    )
    for name, value in (("evidence", cases), ("summary", summary)):
        path = output / f"{name}.json"
        payload = json.dumps(value, allow_nan=False)
        if verify:
            if json.loads(path.read_text()) != json.loads(payload):
                raise ValueError("changed predictions or report")
        else:
            path.write_text(payload)
    return summary


def render(summary):
    return report.table(
        summary["rungs"],
        ["Missing", "Exact signature", "Correct genus", "Coverage / risk at ≤50%"],
        lambda row: (
            [report.counts(row[k], row["attempts"]) for k in ("missing", "exact", "genus")]
            + [report.operating(row["curve"])[1]]
        ),
        labels=LABELS,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Replay local checkpoints and compare predictions and aggregates without retraining",
    )
    args = parser.parse_args()
    os.umask(0o077)
    try:
        summary = run(args.root, args.output, verify=args.verify)
    except Exception:
        raise SystemExit(
            "Study failed. Check the private release, dependencies and fresh destination."
        ) from None
    print(render(summary))
    print(json.dumps({k: summary[k] for k in ("fits", "counts", "supervised", "paired_delta")}))


if __name__ == "__main__":
    main()
