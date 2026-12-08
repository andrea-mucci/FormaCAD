"""Reconcile trusted CPU development results against the original local release.

This command has no test intake path. Transport authenticity and the provenance
record come from the operator. Hash checks detect mismatches. They cannot prove
which process produced a draft. Optional overlap counts compare local replay.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from formacad.kernel.axial_program import require
from scripts import check_readability as check

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "scripts/check_readability.py",
    "formacad/models/program.py",
    "formacad/eval/readability.py",
    "formacad/kernel/program.py",
    "formacad/data/camera.py",
}


def source(path):
    resolved = (ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT) and resolved.suffix == ".py", "unexpected source")
    return check.digest(resolved)


def provenance(root, record, weights):
    hashes = record["sources"]
    require(record["weights"] == check.digest(weights), "different weights")
    require(
        record["panel"] == check.digest(root / "eval" / "dev.json"), "different development panel"
    )
    require(
        REQUIRED <= set(hashes) and all(source(k) == v for k, v in hashes.items()),
        "different scorer",
    )


def near(a, b):
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(near(x, y) for x, y in zip(a, b, strict=True))
        )
    if type(a) is float and type(b) is float:
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-3)
    return type(a) is type(b) and a == b


def validate(meta, sha, row, draft, claim):
    expected = {k: v for k, v in meta.items() if k != "truth"}
    require(expected["panel"] in ("train", "dev"), "development captures only")
    failure = {"failure": draft["failure"]} if "failure" in draft else {}
    require(claim == sha and draft == dict(sha=sha, raw=draft["raw"], **failure), "draft mismatch")
    score = row["scores"]["e"]
    require(
        row
        == dict(**expected, sha=sha, drafts={"e": draft["raw"]}, scores={"e": score}, **failure),
        "row mismatch",
    )
    json.dumps(row, allow_nan=False)
    validate_score(meta["truth"], draft["raw"], score)
    require(not failure or draft["raw"] is None, "failed prediction contains draft")


def validate_score(truth, raw, score):
    fields = set(check.metrics.empty())
    require(
        fields <= score.keys() <= fields | {"failure", "geometry_failure", "typed_failure"},
        "wrong score fields",
    )
    require(all(type(score[k]) is int and score[k] in (0, 1) for k in fields), "nonbinary result")
    require(
        score["complete"] <= score["exact"] <= score["executable"]
        and score["geometry"] <= score["executable"],
        "inconsistent result",
    )
    if raw is None:
        require(score == check.metrics.empty(), "missing draft earned credit")
    else:
        require(isinstance(raw, list), "invalid draft")
        # Recheck the non-native typed comparison, including the tolerance gate.
        if truth is None:
            require(not score["exact"] and not score["complete"], "untyped credit")
        elif score["executable"]:
            try:
                diff = check.study.errors(
                    check.readable.canonical(truth), check.readable.canonical(raw)
                )
            except ValueError:
                diff = None
            require(score["exact"] == int(diff is not None), "wrong exact score")
            require(not score["complete"] or check.study.close(diff), "wrong complete score")


def small(path):
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= 65536,
        "invalid result file",
    )
    return check.read_unique(path)


def ingest(root, incoming, arm, count, seed, replay=None):
    if seed == 5700:
        require((arm, count) in check.comparisons(True), "unknown comparison")
    else:
        selected = check.locked(root)
        require(
            seed in check.metrics.SEEDS and (arm, count) == (selected["winner"], selected["count"]),
            "unexpected final development run",
        )
    name = check.label(arm, count, seed)
    weights = check.checked_model(root, arm, count, seed)
    record = small(incoming / (name + ".json"))
    provenance(root, record, weights)
    directory = incoming / name
    seal = check.sealed(root, "dev")
    require(
        {p.name for p in directory.iterdir()}
        == {k + suffix for k in seal for suffix in (".claim", ".draft", ".json")},
        "incomplete development transfer",
    )
    parent = root / "eval" / name
    check.folder(parent)
    dest = parent / "dev"
    counts = Counter()
    with TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "dev"
        stage.mkdir()
        for i, (key, sha) in enumerate(seal.items()):
            if i % 100 == 0:
                check.cool()
            meta, _, _ = check.read(root, key, sha, target=False)
            path = directory / (key + ".json")
            claim_path = path.with_suffix(".claim")
            require(
                not claim_path.is_symlink()
                and claim_path.is_file()
                and claim_path.stat().st_size == 64,
                "invalid receipt",
            )
            claim = claim_path.read_text()
            draft = small(path.with_suffix(".draft"))
            row = small(path)
            validate(meta, sha, row, draft, claim)
            local = stage / path.name
            local.with_suffix(".claim").write_text(claim)
            check.write(local.with_suffix(".draft"), draft)
            check.write(local, row)
            if dest.exists():
                require(small(dest / path.name) == row, "existing result differs")
            if replay is not None and (replay / path.name).exists():
                previous = small(replay / path.name)
                require(previous["sha"] == sha, "changed replay capture")
                counts["overlap"] += 1
                counts["identical"] += int(previous["drafts"] == row["drafts"])
                counts["within_0_001"] += int(near(previous["drafts"]["e"], row["drafts"]["e"]))
                for field in check.metrics.empty():
                    counts["same_" + field] += int(
                        previous["scores"]["e"][field] == row["scores"]["e"][field]
                    )
        if replay is not None:
            require(
                counts["overlap"] > 0
                and small(replay / "binding.json")["weights"] == record["weights"],
                "missing or different replay",
            )
        if not dest.exists():
            stage.rename(dest)
    check.freeze(dest / "provenance.json", record)
    # Existing rows take the evaluator's durable recovery path without inference.
    check.score(root, "dev", 1, arm, count, seed)
    stats = check.verified(root, name, "dev")
    return dict(rows=len(seal), parity=dict(counts), train=stats["train"], dev=stats["dev"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("incoming", type=Path)
    parser.add_argument("arm", choices=("A", "B", "C6", "C12"))
    parser.add_argument("count", type=int)
    parser.add_argument("--seed", type=int, default=5700)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    check.disable_crash_dumps()
    os.umask(0o077)
    root = args.root.resolve()
    check.folder(root / "eval")
    print(
        json.dumps(
            ingest(root, args.incoming, args.arm, args.count, args.seed, args.replay),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
