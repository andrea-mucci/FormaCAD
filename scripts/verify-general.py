"""Replay the packaged language predictions and check the benchmark evidence."""

import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import general as g, general_eval as ev  # noqa: E402
from cadbench.hybrid_native import require  # noqa: E402


def load(name):
    return json.loads((g.OUT / name).read_text())


def main():
    torch.set_num_threads(1)
    model = g.load()
    summary = load("summary.json")
    historical = load("transfer.json")
    digest = ev.transfer.digest
    require(
        digest(g.WEIGHTS)
        == load("model.json")["checkpoint_sha256"]
        == summary["weights_sha256"]
        == historical["weights_sha256"],
        "Checkpoint mismatch",
    )
    require(digest(Path(g.__file__)) == historical["parser_sha256"], "Parser changed")
    require(
        digest(g.OUT / "transfer.jsonl") == historical["scores_sha256"], "Historical scores changed"
    )
    require(digest(g.OUT / "blind.jsonl") == summary["blind_sha256"], "Contrast set changed")
    trials = ev.trials()
    require(
        hashlib.sha256(json.dumps(trials, sort_keys=True).encode()).hexdigest()
        == summary["trials_sha256"],
        "Mixed trials changed",
    )
    mixed = ev.read(g.OUT / "scores.jsonl")
    legacy = ev.read(g.OUT / "transfer.jsonl")
    for r, s in zip(trials, mixed, strict=True):
        require(r["id"] == s["id"] and r["prompt"] == s["prompt"], "Mixed order changed")
        a = ev.predict(model, r["prompt"])
        for k in ("request", "bindings", "questions", "error"):
            require(a.get(k) == s["proposal"].get(k), "Prediction mismatch " + r["id"])
    for split, metrics in summary["splits"].items():
        require(
            ev.metrics([r for r in mixed if r["split"] == split]) == metrics, "Mixed totals changed"
        )
    for (family, r, _), s in zip(ev.transfer.sources(), legacy, strict=True):
        require(
            (family, r["id"], r["prompt"]) == (s["family"], s["id"], s["prompt"]),
            "Historical order changed",
        )
        a = ev.predict(model, r["prompt"])
        for k in ("request", "bindings", "questions"):
            require(
                a.get(k) == (s["prediction"] or {}).get(k),
                "Historical prediction mismatch " + r["id"],
            )
        require(("error" in a) == (s["prediction"] is None), "Historical rejection mismatch")
    require(ev.transfer.stats(legacy) == historical["overall"], "Historical totals changed")
    example = load("example/proposal.json")
    require(
        model.inspect(example["prompt"])["request"]
        == example["request"]
        == load("demo/request.json") | dict(edits=[]),
        "Demo differs from prediction",
    )
    print(
        f"Replayed {len(mixed) + len(legacy)} predictions and the example. Run general_eval to rebuild benchmark solids."
    )


if __name__ == "__main__":
    main()
