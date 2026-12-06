"""Blind prediction followed by nominal and edit comparisons against independent solids."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from .unified import ROOT, WEIGHTS, labels, load
from .unified_data import data
from .unified_geometry import compile_graph, oracle
from .design import build, compare_shapes
from .hybrid_data import worker
from .hybrid_native import require

OUT = ROOT / "results/unified"


def mapped(row, a):
    names = [b["parameter"] for b in a["bindings"]]
    return [
        {names[row["bindings"].index(k)]: v for k, v in patch.items()}
        for patch in row["request"]["edits"]
    ]


def references(row):
    from .geometry import REL_VOLUME

    r = row["request"]
    g = compile_graph(r)
    refs = []
    for patch in [{}, *r["edits"]]:
        target = oracle(r, patch)
        require(
            compare_shapes(target, build(g, patch or None)[0])["ok"], "Bad reference " + row["id"]
        )
        if refs:
            # A volume gap proves two valid solids differ even if subtracting
            # nearly coincident inclined surfaces is numerically inconclusive.
            va, vb = target.Volume(), refs[0].Volume()
            require(
                abs(va - vb) > REL_VOLUME * max(va, vb)
                or compare_shapes(target, refs[0])["status"] == "fail",
                "Ineffective reference edit " + row["id"],
            )
        refs.append(target)
    return refs


def assess(task, refs=None, include_raw=True):
    row, proposal = task
    r = row["request"]
    if refs is None:
        refs = references(row)

    def score(a):
        result = dict(exact=False, nominal=False, all_states=False)
        if not a:
            return result
        try:
            p = a["request"]
            result["exact"] = (
                p == r | dict(edits=[])
                and [b["parameter"] for b in a["bindings"]] == row["bindings"]
            )
            if result["exact"]:
                return dict(exact=True, nominal=True, all_states=True)
            graph = compile_graph(p)
            checks = []
            for target, patch in zip(refs, [{}, *mapped(row, a)], strict=True):
                match = compare_shapes(target, build(graph, patch or None)[0])
                checks.append(match["status"])
                if len(checks) == 1:
                    result["nominal"] = match["ok"]
            result.update(states=checks, all_states=all(c == "pass" for c in checks))
        except Exception as exc:
            result["error"] = str(exc)
        return result

    accepted = proposal if "request" in proposal else None
    final = score(accepted)
    raw = score(proposal.get("original")) if include_raw and proposal.get("repairs") else final
    return dict(
        id=row["id"], split=row["split"], states=len(refs), raw=raw, final=final, proposal=proposal
    )


def summarize(rows):
    return dict(
        n=len(rows),
        reference_states=sum(r["states"] for r in rows),
        returned=sum("request" in r["proposal"] for r in rows),
        changed=sum(bool(r["proposal"].get("repairs")) for r in rows),
        recovered=sum(not r["raw"]["all_states"] and r["final"]["all_states"] for r in rows),
        **{
            stage: {k: sum(r[stage][k] for r in rows) for k in ("exact", "nominal", "all_states")}
            for stage in ("raw", "final")
        },
    )


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = load()
    challenge = OUT / "challenge.jsonl"
    rows = [r for r in data() if r["split"] in ("test", "wording")] + [
        json.loads(s) for s in challenge.read_text().splitlines()
    ]
    tasks = []
    for row in rows:
        labels(row)
        try:
            a = model.inspect(row["prompt"])
        except ValueError as exc:
            a = dict(error=str(exc))
        tasks.append((row, a))
    print("Predictions frozen", len(tasks), flush=True)
    with ProcessPoolExecutor(args.jobs, initializer=worker) as pool:
        results = list(pool.map(assess, tasks))
    summary = dict(
        checkpoint_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        challenge_sha256=hashlib.sha256(challenge.read_bytes()).hexdigest(),
        splits={
            s: summarize([r for r in results if r["split"] == s])
            for s in ("test", "wording", "challenge")
        },
    )
    (OUT / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
