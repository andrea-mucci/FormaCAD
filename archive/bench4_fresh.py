"""Evaluate the correction on separately frozen placement, ambiguity and invalid requests."""

import argparse
from pathlib import Path
from . import bench4 as b, bench4_fresh_cases as f, gen4
from .hybrid_native import require

FROZEN = "f3e21b9e2a846fff7c6f829305bf4bcf8d1e6ecb89cf3d37d88ea3a4804d5e85"


def evaluate():
    rows = list(f.cases())
    require(b.b.fingerprint(rows) == FROZEN, "Fresh challenge changed")
    b.b.worker()
    old = b.load("gen3")
    before = gen4.load(guard=False)
    after = gen4.load(check_bore=False)

    def predict(model, prompt):
        try:
            return b.compact(model.inspect(prompt))
        except ValueError as exc:
            return dict(error=str(exc))

    inputs = []
    for r in rows:
        predictions = {
            k: predict(model, r["prompt"])
            for k, model in [("gen3", old), ("pre_guard", before), ("gen4", after)]
        }
        inputs.append((r | dict(suite="probes"), predictions))
    scored = []
    prior = []
    for r, p in inputs:
        first = b.score((r, dict(gen3=p["gen3"], gen4=p["pre_guard"]), None))
        current = b.score((r, dict(gen3=p["gen3"], gen4=p["gen4"]), None))
        prior.append(first)
        current["predictions"]["pre_guard"] = p["pre_guard"]
        current["scores"]["pre_guard"] = first["scores"]["gen4"]
        current["pre_guard_alternatives"] = first["alternatives"]
        scored.append(current)
    summary = b.totals(scored)
    prev = b.totals(prior)
    for section, groups in summary.items():
        for group, stats in groups.items():
            stats["pre_guard"] = prev[section][group]["gen4"]
    weights = b.bench3.weights() | {"human4.pt": b.b.digest(b.b.ROOT / "weights/human4.pt")}
    return dict(inputs_sha256=FROZEN, weights=weights, summary=summary, rows=scored)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = evaluate()
    b.bench3.dump(a.output, result)
    for k, v in result["summary"]["groups"].items():
        print(k, v["n"], {m: v[m]["pass"] for m in ("gen3", "pre_guard", "gen4")})
