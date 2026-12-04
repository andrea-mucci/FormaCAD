"""Learn what an explicit length describes in historical user questions."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from zlib import crc32

import torch
from torch import nn

from . import human13_data as data
from .hybrid_native import ROOT, require

WEIGHTS = ROOT / "weights/human13.pt"
OUT = ROOT / "results/gen13/human.json"
ROLES = list(data.ROLES.values())
SEED = 130
BINS = 2048
EPOCHS = 18
CUES = dict(
    d="diameter diam dia od id ø ⌀ bore nozzle filament",
    r="radius radii radial",
    t="thickness thick thin thicker thinner gauge",
    w="width wide breadth wider",
    l="length long longer",
    h="height heights tall high taller",
    p="depth deep deeper",
    s="spacing spaced apart gap pitch offset clearance distance",
)
LEXICON = {word: data.ROLES[k] for k, s in CUES.items() for word in s.split()}


def context(m):
    for distance, pair in enumerate(
        zip(m["left"][::-1] + [None] * data.N, m["right"] + [None] * data.N), 1
    ):
        for side, word in zip("LR", pair):
            if word:
                yield distance, side, word


def nearest(m):
    return next((LEXICON[w] for _, _, w in context(m) if w in LEXICON), "unspecified")


def vector(m, use_cues):
    # Hash character trigrams and whole words, keeping argument direction.
    # Separate cue bins avoid collisions with word hashes.
    x = torch.zeros(BINS + 5 * len(ROLES))
    for distance, side, w in context(m):
        weight = 1 / distance
        padded = "^" + w + "$"
        for token, v in [(w, 1.0)] + [(padded[i : i + 3], 0.35) for i in range(len(padded) - 2)]:
            for prefix, scale in [("*", 1), (side, 0.8)]:
                x[crc32((prefix + token).encode()) % BINS] += weight * v * scale
        if use_cues and w in LEXICON:
            group = 1 + int(side == "R") + 2 * int(distance > 1)
            x[BINS + group * len(ROLES) + ROLES.index(LEXICON[w])] += 3 * weight
    if use_cues:
        x[BINS + ROLES.index(nearest(m))] = 1.4
    return x


def network():
    return nn.Sequential(
        nn.Linear(BINS + 5 * len(ROLES), 48), nn.ReLU(), nn.Dropout(0.20), nn.Linear(48, len(ROLES))
    )


def question(m, role, score, threshold):
    targeted = role != "unspecified" and score >= threshold
    value = m["text"]
    ask = (
        f"Is {value} the {role}? Which feature does it refer to?"
        if targeted
        else f"Which feature does {value} describe, and what does it measure?"
    )
    return {k: m[k] for k in ("start", "end", "text", "mm")} | dict(
        role=role, score=score, targeted=targeted, question=ask
    )


def signature():
    return dict(
        schema="formacad.human13.v1",
        sources_sha256=sha256(data.PINS.read_bytes()).hexdigest(),
        roles=ROLES,
    )


@lru_cache(maxsize=2)
def _load(path, mtime):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    require(artifact["signature"] == signature(), "Incompatible source manifest or weights.")
    with torch.random.fork_rng(devices=[]):
        model = network()
    model.load_state_dict(artifact["state"])
    return model.eval(), artifact["threshold"]


@torch.inference_mode()
def suggest(text, weights=WEIGHTS):
    """Review-only hints. No guessed parameter names, edits or unit defaults."""
    matches = list(data.mentions(text))
    if not matches:
        return []
    path = Path(weights)
    model, threshold = _load(path, path.stat().st_mtime_ns)
    scores, indices = model(torch.stack([vector(m, True) for m in matches])).softmax(1).max(1)
    return [question(m, ROLES[i], float(p), threshold) for m, i, p in zip(matches, indices, scores)]


def tune_threshold(truth, preds, scores):
    # One incorrect leading question costs three useful targeted questions.
    # On utility ties prefer the higher threshold. Always allow full abstention.
    def utility(t):
        return sum(
            1 if y == g else -3
            for y, g, p in zip(truth, preds, scores)
            if g != "unspecified" and p >= t
        )

    return max([i / 20 for i in range(21)] + [1.01], key=lambda t: (utility(t), t))


def fit(train, valid, cues):
    torch.manual_seed(SEED)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    x = torch.stack([vector(m, cues) for m in train + valid])
    y = torch.tensor([ROLES.index(m["role"]) for m in train + valid])
    n = len(train)
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for idx in torch.randperm(n).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x[idx]), y[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = float(nn.functional.cross_entropy(model(x[n:]), y[n:]))
        if loss < best:
            best = loss
            chosen = epoch
            state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval(), chosen


@torch.inference_mode()
def predict(model, rows, cues):
    probs = model(torch.stack([vector(m, cues) for m in rows])).softmax(1)
    scores, indices = probs.max(1)
    return [ROLES[i] for i in indices], scores.tolist()


def ratio(a, b):
    return round(a / b, 5) if b else None


def counts(truth, preds):
    n = len(truth)
    hits = sum(a == b for a, b in zip(truth, preds))
    return dict(n=n, correct=hits, accuracy=ratio(hits, n))


def paired_interval(rows, preds, baseline):
    """Resample writers, keeping all their mentions and paired predictions together."""
    writers = {}
    for row, guess, control in zip(rows, preds, baseline, strict=True):
        pair = writers.setdefault(row["author"], [0, 0])
        pair[0] += int(guess == row["role"]) - int(control == row["role"])
        pair[1] += 1
    blocks = list(writers.values())
    rng = Random(SEED)
    deltas = []
    for _ in range(4000):
        sample = rng.choices(blocks, k=len(blocks))
        deltas.append(sum(d for d, n in sample) / sum(n for d, n in sample))
    deltas.sort()
    return [round(deltas[i], 5) for i in (100, 3899)]


def evaluate(rows, model, plain, majority, threshold):
    actual = [m["role"] for m in rows]
    preds, scores = predict(model, rows, True)
    plain_preds, _ = predict(plain, rows, False)
    lexical = list(map(nearest, rows))
    records = []
    for m, g, p, b, cue in zip(rows, preds, scores, plain_preds, lexical):
        q = question(m, g, p, threshold)
        records.append(
            {k: m[k] for k in ("site", "post", "paragraph", "start", "role")}
            | dict(
                prediction=g, score=round(p, 6), targeted=q["targeted"], words_only=b, nearest=cue
            )
        )
    focused = [r for r in records if r["targeted"]]
    correct = sum(r["role"] == r["prediction"] for r in focused)

    def breakdown(selected):
        return counts([r["role"] for r in selected], [r["prediction"] for r in selected])

    return dict(
        majority=counts(actual, [majority] * len(rows)),
        nearest=counts(actual, lexical),
        words_only=counts(actual, plain_preds),
        model=counts(actual, preds),
        model_minus_nearest_writer_bootstrap95=paired_interval(rows, preds, lexical),
        without_lexicon_match=breakdown([r for r in records if r["nearest"] == "unspecified"]),
        by_role={k: breakdown([r for r in records if r["role"] == k]) for k in ROLES},
        targeted=dict(
            n=len(focused),
            correct=correct,
            precision=ratio(correct, len(focused)),
            coverage=ratio(len(focused), len(rows)),
        ),
        records=records,
    )


def benchmark(cache=None, offline=False):
    torch.set_num_threads(1)
    samples = list(data.rows(cache, offline))
    groups = {
        s: [m for m in samples if m["split"] == s]
        for s in ("train", "validation", "test", "transfer")
    }
    train, valid = groups["train"], groups["validation"]
    majority = Counter(m["role"] for m in train).most_common(1)[0][0]
    model, epoch = fit(train, valid, True)
    plain, plain_epoch = fit(train, valid, False)
    threshold = tune_threshold([m["role"] for m in valid], *predict(model, valid, True))
    artifact = dict(signature=signature(), state=model.state_dict(), threshold=threshold)
    splits = {
        s: dict(
            mentions=len(ms),
            questions=len({(m["site"], m["post"]) for m in ms}),
            writers=len({m["author"] for m in ms}),
            sites=dict(Counter(m["site"] for m in ms)),
        )
        for s, ms in groups.items()
    }
    report = signature() | dict(
        license="CC BY-SA 4.0. Attribution and changes in cadbench/human13_sources.json and HUMAN13.md.",
        scope="AI annotations of selected explicit lengths in historical user questions. Scores measure role classification only. No participant submissions or automatic edits.",
        seed=SEED,
        parameters=sum(p.numel() for p in model.parameters()),
        epoch=epoch,
        words_only_epoch=plain_epoch,
        threshold=threshold,
        majority=majority,
        splits=splits,
        **{
            s: evaluate(ms, model, plain, majority, threshold)
            for s, ms in groups.items()
            if s != "train"
        },
    )
    return artifact, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("text")
    inspect.add_argument("--weights", type=Path, default=WEIGHTS)
    for cmd in ("fit", "verify"):
        p = sub.add_parser(cmd)
        p.add_argument("--cache", type=Path)
        p.add_argument("--offline", action="store_true")
        p.add_argument("--weights", type=Path, default=WEIGHTS)
        p.add_argument("--report", type=Path, default=OUT)
    args = parser.parse_args()
    if args.command == "inspect":
        print(json.dumps(suggest(args.text, args.weights), indent=2, ensure_ascii=False))
        return
    require(
        args.weights.resolve() != args.report.resolve(),
        "Choose separate paths for the weights and report.",
    )
    artifact, report = benchmark(args.cache, args.offline)
    if args.command == "verify":
        saved = torch.load(args.weights, map_location="cpu", weights_only=True)
        a, b = saved.pop("state"), artifact.pop("state")
        require(
            saved == artifact and a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a),
            "Checkpoint differs after refit.",
        )
        require(report == json.loads(args.report.read_text()), "Report differs after refit.")
        print("Verified checkpoint tensors and report.")
        return
    for target in (args.weights, args.report):
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            path = Path(tmp) / target.name
            if target == args.weights:
                torch.save(artifact, path)
            else:
                path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            path.replace(target)
    print(json.dumps({s: report[s]["model"] for s in ("validation", "test", "transfer")}, indent=2))


if __name__ == "__main__":
    main()
