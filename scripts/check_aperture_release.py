"""Reproject the Gen-57 original meshes into both labels of the actual training release."""

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import readable
from formacad.kernel.axial_program import require
from scripts import check_readability as common, detail_panel, select_robust, verify_aligned

COUNT = 192_000
POSES = 2


def manifest(directory):
    path = directory / f"manifest-{COUNT}.json"
    content = path.read_bytes()
    rows = json.loads(content)
    require(
        [r["start"] for r in rows] == list(range(0, COUNT, readable.SHARD)),
        "incomplete training manifest",
    )
    return hashlib.sha256(content).hexdigest(), rows


def check_pair(original_bytes, aligned_bytes, start):
    """Compare every canonical token and number, including yaw and rigid translation."""
    with np.load(BytesIO(original_bytes), allow_pickle=False) as data:
        signatures = [common.signature(json.loads(code)).hex() for code in data["program"]]
        local = {start + i: sig for i, sig in enumerate(signatures) if start + i < 1000}
        expected = verify_aligned.projected(data, start, set(), local)
    with np.load(BytesIO(aligned_bytes), allow_pickle=False) as data:
        actual = data["program"]
    require(
        actual.shape == (readable.SHARD, POSES) and len(signatures) == readable.SHARD,
        "wrong label count",
    )
    equal = 0
    for actual_text, expected_text in zip(actual.flat, np.asarray(expected).flat, strict=True):
        if actual_text == expected_text:
            equal += 1
        else:
            require(
                verify_aligned.same_label(actual_text, expected_text),
                "training pose or operations differ",
            )
    return dict(
        designs=len(signatures),
        poses=int(actual.size),
        byte_exact_labels=equal,
        signatures=detail_panel.binding(signatures),
    )


def verify(root):
    """Bind the indexed original-signature inventory, receipts and both release manifests."""
    checks = root / "checks"
    release = checks / "release"
    summary = common.read_unique(release / "summary.json")
    original_index = common.read_unique(checks / "training.json")
    aligned_manifest, aligned = manifest(root / "train")
    require(
        original_index["manifest"] == summary["original_manifest"]
        and summary["aligned_manifest"] == aligned_manifest
        and summary["training"] == select_robust.training(root),
        "training release mismatch",
    )
    original_hashes = []
    for item in aligned:
        name = f"shard-{item['start']:06d}"
        receipt = release / (name + ".json")
        signatures = checks / (name + ".json")
        require(
            summary["shards"][name] == common.digest(receipt)
            and original_index["shards"][name] == common.digest(signatures),
            "changed release receipt",
        )
        row, source = map(common.read_unique, (receipt, signatures))
        require(
            row["start"] == item["start"]
            and row["aligned"] == item["sha256"]
            and row["original"] == source["sha"]
            and row["signatures"] == detail_panel.binding(source["signatures"])
            and row["designs"] == readable.SHARD
            and row["poses"] == POSES * readable.SHARD,
            "changed source, training labels or signature order",
        )
        original_hashes.append(bytes.fromhex(row["original"]))
    require(
        summary["original_training"] == hashlib.sha256(b"".join(original_hashes)).hexdigest()
        and summary["designs"] == COUNT
        and summary["poses"] == POSES * COUNT
        and len(summary["shards"]) == len(aligned),
        "incomplete pose audit",
    )
    return common.digest(release / "summary.json")


def run(root, original):
    destination = root / "checks" / "release"
    common.folder(destination)
    original_manifest, source = manifest(original)
    aligned_manifest, aligned = manifest(root / "train")
    receipts = {}
    exact = 0
    for index, (a, b) in enumerate(zip(source, aligned, strict=True)):
        start = a["start"]
        name = f"shard-{start:06d}"
        path = destination / (name + ".json")
        # Read each archive once. Hash the same bytes whose labels we validate.
        raw = readable._path(original, start).read_bytes()
        encoded = readable._path(root / "train", start).read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == a["sha256"]
            and hashlib.sha256(encoded).hexdigest() == b["sha256"],
            "training archive checksum mismatch",
        )
        identity = dict(start=start, original=a["sha256"], aligned=b["sha256"])
        if path.exists():
            row = common.read_unique(path)
            require(
                all(row[k] == v for k, v in identity.items())
                and row["poses"] == POSES * readable.SHARD,
                "stale pose receipt",
            )
        else:
            row = dict(**identity, **check_pair(raw, encoded, start))
            common.freeze(path, row)
        exact += row["byte_exact_labels"]
        receipts[name] = common.digest(path)
        if (index + 1) % 100 == 0:
            print("verified training designs", (index + 1) * readable.SHARD, flush=True)
    require(
        manifest(original)[0] == original_manifest
        and manifest(root / "train")[0] == aligned_manifest,
        "manifest changed during audit",
    )
    summary = dict(
        original_manifest=original_manifest,
        aligned_manifest=aligned_manifest,
        original_training=hashlib.sha256(
            b"".join(bytes.fromhex(r["sha256"]) for r in source)
        ).hexdigest(),
        training=select_robust.training(root),
        designs=COUNT,
        poses=POSES * COUNT,
        byte_exact_labels=exact,
        atol=1e-10,
        shards=receipts,
    )
    common.freeze(destination / "summary.json", summary)
    print("verified canonical pose labels", summary["poses"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.original)
