"""Separate architecture and dimension decoding effects on identical editable graph targets."""

from collections import Counter
from decimal import Decimal
import json

import torch

from . import bench9, model9, model10, pointers9, wording9
from .hybrid_native import require

BASE = bench9.base.b


def measurements(text):
    ts = model10.scan(text)
    mapping = model10.units(ts)
    return [
        Decimal(text[t.start : t.end]) * Decimal(model9.w.MM[ts[mapping[i]].word])
        for i, t in enumerate(ts)
        if t.word == "<n>"
    ]


def metric_variant(row):
    """Change one explicit length to centimetres and state the default for all bare values."""
    text = row["text"]
    ts = model9.scan(text)
    units = model9.units(ts)
    # Prefer a nonzero feature value with an implicit unit to avoid disturbing
    # a shared suffix. Target numbers are integer millimetres in this generator.
    for name, span in row["spans"].items():
        if not name.startswith("f") or "value" not in span:
            continue
        a, b = span["value"]
        value = Decimal(text[a:b])
        j = next(i for i, t in enumerate(ts) if t.start == a)
        if not value or ts[units[j]].word != "mm":
            continue
        if units[j] == j + 1:
            if list(units.values()).count(j + 1) > 1:
                continue
            b = ts[j + 1].end
        changed = f"Dimensions in mm. {text[:a]}{value / 10:f} cm{text[b:]}"
        require(
            measurements(text) == measurements(changed), "Unit conversion altered a measurement"
        )
        return dict(text=changed, request=row["request"])
    return None


def result(predict, path, row):
    try:
        candidate = predict(row["text"], path)
    except ValueError:
        return "refused"
    require(model10.replay(candidate) == candidate["request"], "Replay changed a proposed graph")
    return "exact" if candidate["request"] == row["request"] else "wrong"


def evaluate(rows):
    predictions = {}
    for size, path in (("small", model9.WEIGHTS), ("large", model10.WEIGHTS)):
        for decoder in (model9, model10):
            key = size + "_" + decoder.__name__.split(".")[-1]
            predictions[key] = [result(decoder.predict, path, r) for r in rows]
    comparisons = {}
    for decoder in ("model9", "model10"):
        pairs = zip(predictions["small_" + decoder], predictions["large_" + decoder], strict=True)
        comparisons[decoder] = dict(Counter(a + "_to_" + b for a, b in pairs))
    return dict(
        n=len(rows),
        inputs_sha256=BASE.fingerprint(rows),
        scores={k: dict(Counter(v)) for k, v in predictions.items()},
        small_to_large=comparisons,
    )


def run():
    torch.set_num_threads(1)
    checkpoints = {}
    for path in (model9.WEIGHTS, model10.WEIGHTS):
        net, vocab = model10.load(path)
        obj = torch.load(path, map_location="cpu", weights_only=True)
        checkpoints[path.name] = dict(
            sha256=BASE.digest(path),
            parameters=sum(p.numel() for p in net.parameters()),
            width=net.embed.embedding_dim,
            layers=len(net.encoder.layers),
            loss=obj["loss"],
            synthetic=obj["synthetic"],
            extra=obj["extra"],
        )
    require(model10.load(model9.WEIGHTS)[1] == vocab, "Different training vocabularies")
    held = list(pointers9.holdout(vocab))
    pairs = [(r, v) for r in held if (v := metric_variant(r)) is not None]
    valid = [r for r in wording9.inputs() if r["request"] is not None]
    return dict(
        checkpoints=checkpoints,
        criterion="Exact editable request before geometry, without supplied anchors",
        wording=evaluate(valid),
        gen9_development=evaluate([r for r in valid if r["suite"].startswith("new_")]),
        synthetic=evaluate(held),
        unit_original=evaluate([r for r, _ in pairs]),
        unit_variant=evaluate([v for _, v in pairs]),
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
