"""Audit the post-challenge diameter rejection without rewriting the frozen scores."""

import argparse
from pathlib import Path
from . import bench4 as b, bench4_fresh_cases, evidence4, gen4
from .hybrid_native import require


def evaluate():
    import torch

    torch.set_num_threads(1)
    # A deterministic input-only rejection is the sole change since the fresh test.
    # Prove that no main comparison input takes the new rejection branch.
    main = list(b.cases())
    for r in main:
        evidence4.check_bore(r["prompt"])
    old = b.read(b.b.ROOT / "results/gen4/fresh.json")
    rows = list(bench4_fresh_cases.cases())
    require(b.b.fingerprint(rows) == old["inputs_sha256"], "Changed challenge inputs")
    model = gen4.load()
    results = []
    for r, previous in zip(rows, old["rows"], strict=True):
        try:
            a = b.compact(model.inspect(r["prompt"]))
        except ValueError as exc:
            a = dict(error=str(exc))
        before = previous["predictions"]["gen4"]
        changed = b.b.decisions(a) != b.b.decisions(before)
        if changed:
            require(
                "request" not in a and "Which diameter" in a["error"],
                "Unexpected prediction change",
            )
        passed = (
            previous["scores"]["gen4"]["all_states"] if not changed else r["group"] == "invalid"
        )
        results.append(
            dict(id=r["id"], group=r["group"], changed=changed, passed=passed, error=a.get("error"))
        )
    return dict(
        main_inputs_unchanged=len(main),
        challenge_sha256=old["inputs_sha256"],
        post_test=True,
        passed=sum(r["passed"] for r in results),
        rows=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    b.bench3.dump(p.parse_args().output, evaluate())
