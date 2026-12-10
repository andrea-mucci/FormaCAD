"""Reconcile synthetic split identities and training shards on the local host."""

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import numpy as np
from formacad.data import camera, readable
from formacad.eval import scan_frame
from formacad.kernel.axial_program import require
from scripts import (
    aligned_panel as panel,
    check_detail,
    check_readability as common,
    detail_panel as old,
)


def projected(data, start, seen, rescans):
    """Independently recover both scan-frame labels from the original mesh and program."""
    triangles = data["clean_triangles"]
    end = 0
    pairs = []
    for i, (text, sizes) in enumerate(zip(data["program"], data["sizes"], strict=True), start):
        lengths = json.loads(sizes)
        end += sum(lengths)
        require(lengths[-1] > 0 and end <= len(triangles), "bad source mesh boundaries")
        tri = triangles[end - lengths[-1] : end]
        code = json.loads(text)
        sig = common.signature(code).hex()
        require(sig not in seen, "training overlap")
        if i < 1000:
            require(rescans[i] == sig, "wrong rescan source")
        pairs.append(
            [
                json.dumps(scan_frame.label(code, *scan_frame.pose(tri, [i, j])), allow_nan=False)
                for j in range(2)
            ]
        )
    require(len(pairs) == 64 and end == len(triangles), "incomplete source shard")
    return pairs


def same_label(actual, expected):
    if actual == expected:
        return True
    # Allow roundoff across CPU implementations of rotation arithmetic.
    left, right = map(json.loads, (actual, expected))
    return len(left) == len(right) and all(
        len(a) == len(b)
        and all(
            x == y if isinstance(y, str) else np.isclose(x, y, atol=1e-10, rtol=0)
            for x, y in zip(a, b, strict=True)
        )
        for a, b in zip(left, right, strict=True)
    )


def panels(root):
    seals = {}
    seen = set()
    rescans = {}
    shifts = {}
    cameras = set()
    for split in panel.GROUPS:
        seal = common.read_unique(root / (split + ".json"))
        expected = {old.key(p, i) for p, i in panel.plan(split)}
        require(seal.keys() == expected, "incomplete local panel")
        seals[split] = old.binding(seal)
        # Preserve panel order so every shifted scan follows its ordinary partner.
        for p, i in panel.plan(split):
            key = old.key(p, i)
            raw = (root / "panel" / (key + ".npz")).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == seal[key], "changed local panel")
            with np.load(BytesIO(raw), allow_pickle=False) as data:
                meta = json.loads(str(data["metadata"]))
                obs = {name: data[name] for name in camera.CAMERA_FIELDS}
                require(meta["camera"] == camera.camera_digest(obs), "changed observation")
            p, index = key.split("-")
            require(
                meta["panel"] == p and meta["camera"] not in cameras, "duplicate or mislabeled scan"
            )
            cameras.add(meta["camera"])
            sig = meta["signature"]
            if p == "train":
                rescans[int(index)] = sig
            elif split == "shift" and p != "ordinary":
                require(sig == shifts[index], "unpaired shift")
            elif sig:
                require(sig not in seen, "duplicate evaluation design")
                seen.add(sig)
                if p == "ordinary":
                    shifts[index] = sig
    return seals, seen, rescans, cameras


def verify(root, source):
    seals, seen, rescans, cameras = panels(root)
    original = common.read_unique(source / "manifest-192000.json")
    require([r["start"] for r in original] == list(range(0, 192000, 64)), "short original release")
    # Finish each sequential read before switching releases on spinning disks.
    labels = {}
    for record in original:
        start = record["start"]
        path = readable._path(source, start)
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == record["sha256"], "changed training release")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            labels[start] = projected(data, start, seen, rescans)
        if (start + 64) % 6400 == 0:
            print("source checked", start + 64, flush=True)
    converted = []
    for record in original:
        start = record["start"]
        path = readable._path(root / "train", start)
        raw = path.read_bytes()
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            programs = data["program"]
            require(
                programs.shape == (64, 2)
                and all(
                    same_label(a, b)
                    for a, b in zip(programs.flat, np.asarray(labels.pop(start)).flat, strict=True)
                ),
                "scan-frame label mismatch",
            )
        if (start + 64) % 6400 == 0:
            print("paired labels checked", start + 64, flush=True)
        converted.append(dict(start=start, sha256=hashlib.sha256(raw).hexdigest()))
        n = start + 64
        if n in (96000, 192000):
            common.freeze(root / "train" / f"manifest-{n}.json", converted)
            seals[str(n)] = check_detail.train_digest(root, n)
    common.freeze(root / "split.json", dict(**seals, cameras=len(cameras), designs=len(seen)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    os.umask(0o077)
    verify(**vars(parser.parse_args()))
