"""Replay the clause model, verify the stored comparisons and check the automatic route."""

from collections import Counter
from pathlib import Path
import sys
import math

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.binding import RESULTS, WEIGHTS, PREVIOUS, predict  # noqa: E402
from cadbench.binding_eval import models, stats  # noqa: E402
from cadbench.cad_request import route  # noqa: E402
from cadbench.hybrid_data import digest  # noqa: E402
from cadbench.hybrid_eval import read, rows, index  # noqa: E402


def main():
    report = read(RESULTS / "summary.json")
    if report["weights"] != digest(WEIGHTS.read_bytes()) or report["scores"] != digest(
        (RESULTS / "scores.jsonl").read_bytes()
    ):
        raise ValueError("changed checkpoint or scores")
    parser, baseline = models(WEIGHTS)
    targets = index(rows(PREVIOUS / "scores.jsonl"))
    scores = rows(RESULTS / "scores.jsonl")
    if index(scores).keys() != targets.keys():
        raise ValueError("incomplete evaluation")
    routes = Counter()
    for s in scores:
        r = targets[s["id"]]
        pred = predict(parser, baseline, r["prompt"])
        saved = s["proposal"]
        if (
            any(
                pred[k] != saved[k] for k in ("tokens", "previous", "agreement", "values", "prompt")
            )
            or pred["local"].get("links") != saved["local"].get("links")
            or not math.isclose(
                pred["local"].get("score", 0), saved["local"].get("score", 0), abs_tol=1e-5
            )
        ):
            raise ValueError("changed prediction " + s["id"])
        if r["tokens"] is not None:
            routes["fixed", route(r["prompt"])] += 1
    for split in {s["split"] for s in scores}:
        if stats([s for s in scores if s["split"] == split]) != report["groups"][split]:
            raise ValueError("summary mismatch")
    for r in rows(ROOT / "results/position/scores.jsonl"):
        routes["explicit", route(r["prompt"])] += 1
    print(
        "Replayed",
        len(scores),
        "fixed-layout benchmark requests including unsupported cases. Geometry was not rerun.",
    )
    print("Routing on supported requests", dict(routes))


if __name__ == "__main__":
    main()
