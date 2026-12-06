"""Measure overlap with the conversational reader's synthetic training pairs."""

from collections import Counter
import hashlib
import json

from . import human7_intake as keys, model8, model8_train, wording8


def signature(row, vocab):
    text, graph = row["text"], row["request"]
    try:
        ids = tuple(vocab.get(t.word, 1) for t in model8.scan(text))
    except ValueError:
        ids = None
    out = dict(text=text, model_input=ids)
    if graph:
        # Ignore driver magnitudes while retaining named links and their signs.
        topology = graph | dict(parameters=sorted(graph["parameters"]))
        out.update(
            graph=keys.graph_key(graph), topology=keys.graph_key(topology), order=keys.order(graph)
        )
    return out


def audit():
    _, vocab = model8.load()
    seen = {}
    digest = hashlib.sha256()
    n = 0
    for row in model8_train.public_rows():
        n += 1
        digest.update((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
        for k, v in signature(row, vocab).items():
            if v is None:
                raise ValueError("Training prompt cannot be encoded")
            seen.setdefault(k, set()).add(v)
    groups = {}
    for row in wording8.inputs():
        counts = groups.setdefault(row["suite"], Counter())
        counts["n"] += 1
        sig = signature(row, vocab)
        counts["unencodable"] += sig["model_input"] is None
        for k, v in sig.items():
            counts[k] += v in seen[k]
    return dict(
        training=n,
        training_sha256=digest.hexdigest(),
        distinct_training={k: len(v) for k, v in seen.items()},
        weights_sha256=hashlib.sha256(model8.WEIGHTS.read_bytes()).hexdigest(),
        evaluation_matches=groups,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
