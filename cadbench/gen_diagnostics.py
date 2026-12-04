"""Measure free-running relationship programs and post-generation abstentions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import torch
from . import gen_model as m, gen_data as d


def evaluate(split="test"):
    torch.set_num_threads(1)
    model = m.load()
    training = json.loads((d.OUT / "training.json").read_text())
    assert m.digest(m.WEIGHTS) == training["checkpoint_sha256"]

    def ids(words):
        return tuple(model.vocab.get(w, 1) for w in words)

    seen = set()
    normalized = set()
    for part in ("train", "validation", "test"):
        rows = list(d.data(part))
        keys = {d.fingerprint(r["text"]) for r in rows}
        assert len(keys) == len(rows) and not keys & seen
        seen.update(keys)
        sha = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        if part in training["data"]:
            assert sha == training["data"][part]
        if part == split:
            break
        normalized.update(ids(m.tokenize(r["text"], r["kind"])[0]) for r in rows)
    stats = {}
    records = []
    for row in rows:
        words, values = m.tokenize(row["text"], row["kind"])
        tokens, confidence = model.generate(words)
        expected = row["tokens"]
        group = "negative" if expected == ["reject"] else row["kind"]
        c = stats.setdefault(group, Counter())
        c["n"] += 1
        c["seen_token_input"] += ids(words) in normalized
        c["raw_exact"] += tokens == expected
        try:
            output = model.translate(row["text"], row["kind"])
            c["accepted"] += 1
            ok = expected != ["reject"] and output["tokens"] == expected
            c["accepted_wrong"] += not ok
        except ValueError as exc:
            output = {"error": str(exc)}
            ok = expected == ["reject"]
        c["final_correct"] += ok
        records.append(
            dict(**row, raw=tokens, min_probability=confidence, output=output, correct=ok)
        )
    return dict(
        split=split, sha256=sha, checkpoint_sha256=m.digest(m.WEIGHTS), stats=stats, records=records
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--split", choices=("validation", "test"), default="test")
    a = p.parse_args()
    report = evaluate(a.split)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["stats"])
