"""Local split checks, exclusive confirmation reservations and receipt reconciliation."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import readable
from formacad.eval import detail_study as study, scan_frame
from formacad.kernel.axial_program import require
from scripts import check_detail as check, check_readability as common, detail_panel as panel


def split_check(root, source, count):
    seen = set()
    rescans = {}
    cameras = set()
    for split in ("dev", "test"):
        for key in check.captures(root, split):
            with np.load(root / "panel" / (key + ".npz"), allow_pickle=False) as data:
                meta = json.loads(str(data["metadata"]))
            require(meta["camera"] not in cameras, "duplicate capture")
            cameras.add(meta["camera"])
            sig = meta["signature"]
            if meta["panel"] == "train":
                rescans[int(key.split("-")[1])] = sig
            elif sig:
                require(sig not in seen, "duplicate evaluation design")
                seen.add(sig)
    original = common.read_unique(source / f"manifest-{count}.json")
    require([r["start"] for r in original] == list(range(0, count, 64)), "short original release")
    for record in original:
        start = record["start"]
        path = readable._path(source, start)
        require(common.digest(path) == record["sha256"], "changed original release")
        with np.load(path, allow_pickle=False) as data:
            for i, text in enumerate(data["program"], start):
                sig = common.signature(json.loads(text)).hex()
                require(sig not in seen, "training overlap")
                if i < 1000:
                    require(rescans[i] == sig, "wrong rescan source")
    common.freeze(
        root / f"split-{count}.json",
        dict(
            cameras=len(cameras),
            designs=len(seen),
            dev=common.digest(root / "dev.json"),
            test=common.digest(root / "test.json"),
            training=check.train_digest(root, count),
        ),
    )


def reserve(root, label, receipt):
    directory = root / "reservations"
    common.folder(directory)
    path = directory / (label.split("-")[-1] + ".json")
    with path.open("x") as stream:
        json.dump(receipt, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    print(panel.binding(receipt))


def verify(root, label, split, claim=False):
    choice = common.read_unique(root / "selection.json")["choice"]
    count = choice["count"]
    seed = int(label.split("-")[-1])
    require(
        seed in study.SEEDS
        and label == check.name(choice["arm"], count, choice["presentations"], seed),
        "unselected final model",
    )
    seal = check.captures(root, split)
    training = check.train_digest(root, count)
    checked = common.read_unique(root / f"split-{count}.json")
    require(
        checked[split] == common.digest(root / (split + ".json"))
        and checked["training"] == training,
        "changed split",
    )
    receipt = check.evidence(
        root, label, split, panel.binding(seal), training, common.digest(root / "selection.json")
    )
    if claim:
        require(split == "test", "only confirmation needs a reservation")
        return reserve(root, label, receipt)
    if split == "test":
        require(
            common.read_unique(root / "reservations" / f"{seed}.json") == receipt,
            "unreserved result",
        )
    directory = root / "scores" / label
    require(common.read_unique(directory / (split + ".receipt")) == receipt, "changed run")
    counts = Counter()
    for key, sha in seal.items():
        row = common.read_unique(directory / (key + ".json"))
        require(
            row["sha"] == sha
            and (directory / (key + ".claim")).read_text() == sha
            and common.read_unique(directory / (key + ".draft")) == row["draft"],
            "changed attempt",
        )
        with np.load(root / "panel" / (key + ".npz"), allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            pitch = float(data["pitch_mm"])
        truth = meta.pop("truth")
        require(all(row[k] == v for k, v in meta.items()), "changed denominator")
        stages = {"raw": row["draft"]["code"]}
        if split == "test":
            stages.update(continuous=row["fit"]["continuous"], final=row["code"])
            if choice["merged"]:
                stages["merged"] = row["merged_code"]
        for stage, code in stages.items():
            score = row[stage]
            require(
                score["features"]
                == study.features(truth, code if score.get("executable") else None, pitch),
                "wrong feature tally",
            )
            accepted = {"raw": False}
            if split == "test":
                accepted.update(
                    continuous=row["fit"]["continuous_accepted"], final=row["fit"]["accepted"]
                )
                if choice["merged"]:
                    accepted["merged"] = row["merged_fit"]["accepted"]
            require(score["returned"] == int(accepted[stage]), "wrong inspection decision")
            require(
                score.get("complete", 0) <= score.get("exact", 0) <= score.get("executable", 0),
                "inconsistent typed score",
            )
            require(
                score.get("geometry", 0) <= score.get("geometry3", 0), "inconsistent block scores"
            )
            if score.get("executable") and truth is not None:
                diff = scan_frame.errors(truth, code)
                require(score["exact"] == int(diff is not None), "wrong structure")
                require(not score.get("complete") or scan_frame.close(diff), "wrong completion")
            counts[stage] += 1
    print(dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("split", "reserve", "test", "dev"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--count", type=int, choices=(96000, 192000), default=96000)
    parser.add_argument("--label")
    args = parser.parse_args()
    os.umask(0o077)
    common.folder(args.root)
    if args.action == "split":
        split_check(args.root, args.source, args.count)
    else:
        verify(
            args.root,
            args.label,
            "dev" if args.action == "dev" else "test",
            args.action == "reserve",
        )


if __name__ == "__main__":
    main()
