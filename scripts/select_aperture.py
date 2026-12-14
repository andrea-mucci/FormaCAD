"""Audit capture partitions and freeze model-specific Gen-61 policies before confirmation."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from formacad.kernel.axial_program import require
from scripts import aperture_panel as panel, aperture_predict as predict, aperture_study as study
from scripts import check_aperture_release, check_readability as common, detail_panel, select_robust


def collect_training(root, original):
    destination = root / "checks"
    common.folder(destination)
    manifest = common.read_unique(original / "manifest-192000.json")
    require([r["start"] for r in manifest] == list(range(0, 192000, 64)), "wrong training release")
    for record in manifest:
        start = record["start"]
        path = original / f"shard-{start:06d}.npz"
        dest = destination / (path.stem + ".json")
        if dest.exists():
            require(common.read_unique(dest)["sha"] == record["sha256"], "changed source shard")
            continue
        require(common.digest(path) == record["sha256"], "wrong original data")
        with np.load(path, allow_pickle=False) as data:
            signatures = [common.signature(json.loads(code)).hex() for code in data["program"]]
        require(len(signatures) == 64, "short training shard")
        common.freeze(dest, dict(sha=record["sha256"], signatures=signatures))
    common.freeze(
        destination / "training.json",
        dict(
            manifest=common.digest(original / "manifest-192000.json"),
            shards={
                f"shard-{r['start']:06d}": common.digest(
                    destination / f"shard-{r['start']:06d}.json"
                )
                for r in manifest
            },
        ),
    )


def split_check(root, *, protocol=panel):
    release = check_aperture_release.verify(root)
    checks = root / "checks"
    rows = common.read_unique(checks / "training.json")["shards"]
    require(len(rows) == 3000, "missing training shards")
    signatures = []
    for i in range(0, 192000, 64):
        key = f"shard-{i:06d}"
        path = checks / (key + ".json")
        require(common.digest(path) == rows[key], "changed original signatures")
        signatures.extend(common.read_unique(path)["signatures"])
    seen = set(signatures)
    require(len(seen) == 192000, "duplicate training program")
    cameras, pairs, seals = set(), {}, {}
    dev = {}
    shapes = set()
    for split in protocol.GROUPS:
        files = common.read_unique(root / (split + ".json"))
        require(
            set(files) == {detail_panel.key(p, i) for p, i in protocol.plan(split)}, "incomplete seal"
        )
        seals[split] = detail_panel.binding(files)
        for p, i in protocol.plan(split):
            key = detail_panel.key(p, i)
            meta, _, target = detail_panel.read(root, key, files[key])
            require(
                meta["panel"] == p and meta["camera"] not in cameras,
                "duplicate or mislabeled capture",
            )
            cameras.add(meta["camera"])
            sig = meta["signature"]
            if split == "train":
                require(sig == signatures[i], "training recapture mismatch")
            elif split == "shift" and p != "ordinary":
                require(sig == pairs[i], "unpaired shift")
            elif split == "diagnosis":
                require(sig == dev[i], "unpaired diagnostic")
            elif sig:
                require(sig not in seen, "training or evaluation overlap")
                seen.add(sig)
                if p == "dev":
                    dev[i] = sig
                if p == "ordinary":
                    pairs[i] = sig
            else:
                # A rigid transformation preserves the multiset of triangle areas.
                edges = np.diff(target, axis=1)
                areas = np.sort(np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1))
                shape = hashlib.sha256(np.round(areas, 6).tobytes()).hexdigest()
                require(shape not in shapes, "duplicate scope geometry")
                shapes.add(shape)
    result = dict(
        release=release,
        panels=seals,
        captures=len(cameras),
        designs=len(seen),
        scope_shapes=len(shapes),
    )
    common.freeze(checks / "splits.json", result)
    return result


def selection(root, *, t1_seeds=3):
    decision = common.read_unique(root / "training-decision.json")
    longer = "continued-" + predict.BASE[0]
    require(
        decision
        == predict.rules(
            [predict.development(root, b) for b in predict.BASE],
            predict.development(root, predict.T1),
            predict.development(root, longer) if decision["rule9"] is not None else None,
        ),
        "changed training decision",
    )
    if decision["rule8"]:
        require(t1_seeds in (1, 2, 3), "invalid seed count")
        labels = [predict.T1[:-4] + str(6100 + i) for i in range(t1_seeds)]
        if t1_seeds < 3:
            budget = common.read_unique(root / "cloud/seed-budget.json")
            require(
                budget["admitted_final_seeds"] == t1_seeds - 1, "budget reduction not documented"
            )
        if decision["rule9"]:
            timing = common.read_unique(root / "local-training/t1-continuation-decision.json")
            if not timing["skip"]:
                labels.append("continued-" + predict.T1)
    else:
        require(t1_seeds == 3, "stored seeds do not require new training")
        labels = list(predict.BASE)
    models, policies, gates = {}, {}, {}
    training = select_robust.training(root)
    for label in labels:
        checkpoint = root / "models" / (label + ".pt")
        # Validate the receipt and recompute the calibration from these weights' actual dev rows.
        predict.load_model(checkpoint, label, "cpu")
        report = common.read_unique(checkpoint.with_suffix(".json"))
        require(report["sha256"] == training, "wrong training release")
        study.select(root, label, screens=True)
        path = root / "gates" / (label + ".json")
        gate = common.read_unique(path)
        models[label] = common.digest(checkpoint)
        require(models[label] == gate["weights"], "wrong calibration checkpoint")
        policies[label] = dict(
            edits=gate["edit"]["edits"],
            questions=gate["edit"]["questions"],
            **gate["screen"]["policy"],
        )
        gates[label] = common.digest(path)
    require(len(set(models.values())) == len(labels), "duplicate checkpoint")
    splits = common.read_unique(root / "checks/splits.json")
    release = check_aperture_release.verify(root)
    require(release == splits["release"], "different training release audited during split check")
    seals = splits["panels"]
    for s in panel.GROUPS:
        require(
            seals[s] == detail_panel.binding(common.read_unique(root / (s + ".json"))),
            "changed seal",
        )
    lock = dict(
        release=release,
        models=models,
        policies=policies,
        gates=gates,
        panels=seals,
        training=training,
        predictor=predict.source(),
        study=study.source(),
        decision=decision,
    )
    common.freeze(root / "selection.json", lock)
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("training", "splits", "lock"))
    parser.add_argument("--original", type=Path)
    parser.add_argument("--t1-seeds", type=int, default=3)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "training":
        require(args.original is not None, "supply the original training source")
        collect_training(args.root, args.original)
    elif args.action == "splits":
        print(split_check(args.root))
    else:
        print(list(selection(args.root, t1_seeds=args.t1_seeds)["models"]))


if __name__ == "__main__":
    main()
