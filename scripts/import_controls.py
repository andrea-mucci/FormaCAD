"""Verify synthetic control rows locally before re-tallying the original ladder.

Trust the operator for execution provenance. Check membership and transferred
placement of retrieval results. This does not independently repeat the search.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from formacad.kernel.axial_program import require
from scripts import check_readability as check, import_development as intake


def fingerprint(code):
    require(code[-1][0] == "move", "missing retrieval placement")
    return hashlib.sha256(json.dumps(code[:-1], allow_nan=False).encode()).digest()


def bank(root, expected):
    entries = check.read_unique(root / "train" / "manifest-96000.json")
    require(
        [e["start"] for e in entries] == list(range(0, 96000, check.readable.SHARD)),
        "incomplete bank",
    )
    require(
        hashlib.sha256(b"".join(bytes.fromhex(e["sha256"]) for e in entries)).hexdigest()
        == expected,
        "different bank",
    )
    poses = {}
    for i, entry in enumerate(entries):
        if i % 100 == 0:
            check.cool()
        with np.load(
            root / "train" / f"shard-{entry['start']:06d}.npz", allow_pickle=False
        ) as data:
            for raw, centers in zip(data["program"], data["center_mm"], strict=True):
                code = json.loads(raw)
                key = fingerprint(code)
                require(key not in poses, "duplicate training program")
                poses[key] = (np.asarray(code[-1][1:]), centers)
    require(len(poses) == 96000, "short bank")
    return poses


def validate(meta, obs, sha, row, poses):
    drafts, scores = row["drafts"], row["scores"]
    expected = {k: v for k, v in meta.items() if k != "truth"}
    failure = {"failure": row["failure"]} if "failure" in row else {}
    require(
        row == dict(**expected, sha=sha, drafts=drafts, scores=scores, **failure),
        "control row mismatch",
    )
    require(set(drafts) == set(scores) == set("abcd"), "missing control")
    json.dumps(row, allow_nan=False)
    require(
        drafts["a"] == check.study.FIXED and intake.near(drafts["b"], check.study.box(obs)),
        "changed fixed or box estimate",
    )
    for arm in "abcd":
        intake.validate_score(meta["truth"], drafts[arm], scores[arm])
    code = drafts["c"]
    key = fingerprint(code)
    require(key in poses, "retrieval outside training")
    move, centers = poses[key]
    require(
        any(np.array_equal(code[-1][1:], move + obs["center_mm"] - center) for center in centers),
        "changed retrieval placement",
    )


def ingest(root, incoming, split="dev"):
    require(split in ("dev", "test"), "unknown panel")
    if split == "test":
        from scripts.import_confirmation import reservation

        _, _, _, record = reservation(root, None)
        require(
            intake.small(incoming / "base-test.receipt") == record["receipt"],
            "wrong remote reservation",
        )
    name = "base-" + split
    directory = incoming / name
    record = intake.small(incoming / (name + ".json"))
    hashes = record["sources"]
    required = (intake.REQUIRED - {"formacad/models/program.py"}) | {
        "formacad/solvers/stock_family.py",
        "scripts/check_compositions.py",
    }
    require(
        required <= set(hashes) and all(intake.source(k) == v for k, v in hashes.items()),
        "different scorer",
    )
    require(
        record["panel"] == check.digest(root / "eval" / (split + ".json")), "changed control panel"
    )
    seal = check.sealed(root, split)
    require(
        {p.name for p in directory.iterdir()} == {k + ".json" for k in seal},
        "incomplete control transfer",
    )
    poses = bank(root, record["bank"])
    parent = root / "eval" / "base"
    check.folder(parent)
    dest = parent / split
    neighbors = {}
    with TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / split
        stage.mkdir()
        for i, (key, sha) in enumerate(seal.items()):
            if i % 100 == 0:
                check.cool()
            meta, obs, _ = check.read(root, key, sha, target=False)
            path = directory / (key + ".json")
            row = intake.small(path)
            validate(meta, obs, sha, row, poses)
            neighbors[key] = row["drafts"]["c"]
            check.write(stage / path.name, row)
            if dest.exists():
                require(intake.small(dest / path.name) == row, "existing control differs")
        check.freeze(root / "eval" / ("retrieval-" + split + ".json"), neighbors)
        if not dest.exists():
            stage.rename(dest)
    check.freeze(dest / "provenance.json", record)
    check.score(root, split, 1)
    results = check.verified(root, "base", split)
    return dict(rows=len(seal), primary=results[split])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("incoming", type=Path)
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="test requires prior base reservation via import_confirmation",
    )
    args = parser.parse_args()
    check.disable_crash_dumps()
    os.umask(0o077)
    root = args.root.resolve()
    check.folder(root / "eval")
    print(json.dumps(ingest(root, args.incoming, args.split), sort_keys=True))


if __name__ == "__main__":
    main()
