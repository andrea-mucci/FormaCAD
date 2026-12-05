"""Retrain the shared retrieval encoder with a screened private Thingi10K batch."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import (
    organic16 as o,
    thingi_source,
    unified19 as u,
    unified19_eval as ev,
    unified19_train as train,
)
from .unified19_data import arrays, read


def run(cache, extra, output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base, ledger = train.verify(cache)
    incoming = read(extra / "manifest.json")
    x, y = thingi_source.load(extra)
    additions = [incoming["provenance"][k] for k in incoming["ids"]]
    for field in ("asset_id", "sha256", "source", "project_id", "family_id"):
        blocked = {r[field] for r in ledger["accepted"].values()}
        o.check(not any(r[field] in blocked for r in additions), "overlap with earlier split")
    a, b = arrays(cache, "train")
    o.check(len(a) == len(b) == len(ledger["train"]), "base count mismatch")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    model = train.fit(np.concatenate([a, x]), np.concatenate([b, y]))
    path = output / "model.pt"
    torch.save(dict(schema=u.SCHEMA, vocab=u.VOCAB, model=model.state_dict(), private=True), path)
    report = dict(
        split_sha256=base["split_sha256"],
        base_sha256=base["digests"]["train"],
        extra_sha256=incoming["training_sha256"],
        weights_sha256=o.digest(path.read_bytes()),
        base_count=len(a),
        added=len(x),
        seed=train.SEED,
        updates=train.STEPS,
        scope="New private fit with additional training observations. Keep the earlier holdout fixed. Synthetic shape labels only. Never release weights.",
    )
    o.write(output / "training.json", report)
    frozen, previous, _, _ = ev.frozen(output, Path(base["previous"]))
    result = ev.evaluate(frozen, previous, *arrays(cache, "holdout"))
    o.write(output / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "extra", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
