"""Freeze development decisions before any confirmation predictions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from formacad.kernel.axial_program import require
from scripts import robust_study as study, resolution_oracle, gate_edits

read = study.common.read_unique
binding = study.detail_panel.binding
freeze = study.common.freeze


def split_check(root, original):
    from formacad.data import readable

    seen = set()
    cameras = set()
    reference = {}
    seals = {}
    for split in ("dev", "defects", "train", "test", "shift"):
        inputs = read(root / (split + ".json"))
        require(inputs == study.seal(root, split), "incomplete or changed panel")
        seals[split] = binding(inputs)
        for panel, i in study.panel.plan(split):
            key = study.detail_panel.key(panel, i)
            meta, _, _ = study.detail_panel.read(root, key, inputs[key])
            sig = meta["signature"]
            require(
                meta["panel"] == panel and meta["camera"] not in cameras,
                "duplicate or mislabeled capture",
            )
            cameras.add(meta["camera"])
            if split == "defects" or (split == "shift" and panel != "ordinary"):
                require(
                    reference["dev" if split == "defects" else "ordinary", i] == sig,
                    "unpaired capture",
                )
            elif sig:
                reference[panel, i] = sig
                require(sig not in seen, "duplicate design")
                seen.add(sig)
    manifest = read(original / "manifest-192000.json")
    require([r["start"] for r in manifest] == list(range(0, 192000, 64)), "incomplete training")
    for record in manifest:
        start = record["start"]
        path = readable._path(original, start)
        require(study.common.digest(path) == record["sha256"], "changed original")
        with np.load(path, allow_pickle=False) as data:
            require(len(data["program"]) == 64, "short shard")
            for i, text in enumerate(data["program"], start):
                sig = study.common.signature(json.loads(text)).hex()
                if i < 1000:
                    require(reference["train", i] == sig, "rescan mismatch")
                else:
                    require(sig not in seen, "overlap with training")
                    seen.add(sig)
    freeze(root / "split.json", dict(panels=seals, cameras=len(cameras), designs=len(seen)))


def training(root):
    hashes = hashlib.sha256()
    rows = read(root / "train/manifest-192000.json")
    require([r["start"] for r in rows] == list(range(0, 192000, 64)), "wrong release")
    for row in rows:
        hashes.update(bytes.fromhex(row["sha256"]))
    return hashes.hexdigest()


def select(root, drop_long=False, drop_loop=False):
    require(not drop_loop or drop_long, "drop extension first")
    oracle = resolution_oracle.verified(root / "resolution")
    gates = read(root / "gates.json")
    gate_edits.run(root, "select", 1)
    digest = training(root)

    def summary(label, split):
        folder = root / "scores" / label
        receipt = read(folder / (split + ".binding"))
        require(
            receipt["training"] == digest
            and receipt["panel"] == binding(read(root / (split + ".json")))
            and receipt["weights"] == study.common.digest(root / "models" / (label + ".pt")),
            "mismatched development result",
        )
        return study.verified_summary(root, label, split)["counts"]

    def exact(label):
        row = summary(label, "dev")["raw"]["dev"]
        require(row["n"] == 1000, "missing development attempts")
        return row["exact"]

    def shifted(label):
        rows = summary(label, "defects")["continuous"]
        require(all(rows[p]["n"] == 500 for p in ("dcorr", "dpatch")), "missing development shifts")
        return sum(rows[p]["complete"] for p in ("dcorr", "dpatch"))

    evidence = dict(
        base=[exact(k) for k in study.BASE],
        ordinary=exact("defect-P2-192000-2400000-6000"),
        reference=shifted("base5900"),
        shifted=shifted("defect-P2-192000-2400000-6000"),
        p4=None if drop_loop else exact("P4-192000-2400000-6000"),
        long=None if drop_long else exact("P2-192000-4800000-6000"),
    )
    result = dict(
        **study.choose(**evidence),
        evidence=evidence,
        training=digest,
        policy=gates["policy"],
        matched_pair=oracle["matched_pair"],
    )
    freeze(root / "decision.json", result)
    return result


def lock(root):
    choice = read(root / "decision.json")
    require(
        choice == select(root, choice["extension"] is None, choice["rule7"] is None),
        "changed decision",
    )
    seals = read(root / "split.json")["panels"]
    models = {}
    for i in range(1, 4):
        reuse = choice["arm"] == "P2" and not choice["defects"] and not choice["extension"]
        seed = 5900 + i if reuse else 6000 + i
        label = (
            study.BASE[i]
            if reuse
            else ("defect-" if choice["defects"] else "")
            + f"{choice['arm']}-192000-{choice['presentations']}-{seed}"
        )
        record = study.record(root, label, "test", choice["policy"], {})
        require(
            record["seed"] == seed
            and all(
                record[k] == choice[k] for k in ("training", "arm", "defects", "presentations")
            ),
            "unselected checkpoint",
        )
        models[label] = record["weights"]
    require(len(set(models.values())) == 3, "duplicate confirmation weights")
    freeze(
        root / "selection.json", dict(**choice, panels=seals, source=study.source(), models=models)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["splits", "select", "lock"])
    parser.add_argument("--original", type=Path)
    parser.add_argument("--drop-long", action="store_true")
    parser.add_argument("--drop-loop", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "splits":
        split_check(args.root, args.original)
    elif args.action == "select":
        print(select(args.root, args.drop_long, args.drop_loop))
    else:
        lock(args.root)
