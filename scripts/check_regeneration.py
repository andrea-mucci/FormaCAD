"""Reconcile local and temporary seals without transferring a local manifest.

Sensor arrays and metadata must be exactly equal. Only aligned target mesh
coordinates may differ, by at most 1e-10 mm. Retain both hashes and both files.
"""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import numpy as np
from scripts import robust_study as study

require = study.require
read = study.common.read_unique
freeze = study.common.freeze
binding = study.detail_panel.binding


def compare(left, right):
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        require(
            len(a.files) == len(set(a.files)) == len(b.files)
            and set(a.files) == set(b.files)
            and "target" in a.files,
            "different fields",
        )
        for k in a.files:
            x, y = a[k], b[k]
            study.require(x.dtype == y.dtype and x.shape == y.shape, "different layout")
            if k == "target":
                require(
                    x.dtype.kind == "f" and x.ndim == 3 and x.shape[1:] == (3, 3), "invalid target"
                )
                error = float(np.max(abs(x - y)))
                study.require(error <= 1e-10, "changed target")
            else:
                study.require(np.array_equal(x, y), "changed observation or metadata")
        return error


def verify(root, split, hashes, alternate):
    local = study.seal(root, split)
    study.require(
        local == study.common.read_unique(root / (split + ".json")), "changed local panel"
    )
    remote = {}
    changes = {}
    for line in hashes.read_text().splitlines():
        digest, name = line.split()
        key = name.removesuffix(".npz")
        if key not in local:
            continue
        study.require(name == key + ".npz" and key not in remote, "duplicate or invalid name")
        remote[key] = digest
        if digest != local[key]:
            path = alternate / name
            study.require(study.common.digest(path) == digest, "wrong temporary capture")
            changes[key] = dict(
                local=local[key], remote=digest, max_mm=compare(root / "panel" / name, path)
            )
    study.require(remote.keys() == local.keys(), "missing temporary captures")
    result = dict(
        local=study.detail_panel.binding(local),
        remote=study.detail_panel.binding(remote),
        changes=changes,
    )
    study.common.freeze(root / (split + ".equivalence"), result)
    return result


def equivalent(root, split, alternate):
    """Reconstruct both panel digests. Recheck every exception against retained bytes."""
    local = study.seal(root, split)
    require(local == read(root / (split + ".json")), "changed local panel")
    eq = read(root / (split + ".equivalence"))
    require(eq["changes"].keys() <= local.keys(), "unknown exception")
    remote = dict(local)
    for key, entry in eq["changes"].items():
        require(alternate is not None, "alternate copies required")
        name = key + ".npz"
        other = alternate / name
        remote[key] = study.common.digest(other)
        require(
            remote[key] != local[key]
            and entry
            == dict(
                local=local[key], remote=remote[key], max_mm=compare(root / "panel" / name, other)
            ),
            "unverified exception",
        )
    require(
        eq["local"] == binding(local) and eq["remote"] == binding(remote), "panel digest mismatch"
    )
    return local, remote


def prediction(folder, key, sha):
    pred = read(folder / (key + ".draft"))
    require(
        pred["sha"] == sha == (folder / (key + ".claim")).read_text(), "prediction claim mismatch"
    )
    require(set(pred) in ({"sha", "passes"}, {"sha", "failure"}), "invalid prediction")
    if "failure" in pred:
        require(isinstance(pred["failure"], str) and bool(pred["failure"]), "missing failure")
    else:
        require(isinstance(pred["passes"], list), "missing predictions")
    return pred


def checked_case(root, src, dst, key, local, remote, mode, replay, passes):
    pred = prediction(src, key, remote)
    row = read(src / mode / (key + ".json"))
    require(row["sha"] == remote, "score capture mismatch")
    with np.load(root / "panel" / (key + ".npz"), allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
    require(
        meta["panel"] == key.rsplit("-", 1)[0] and all(row[k] == v for k, v in meta.items()),
        "score metadata mismatch",
    )
    if replay:
        original = prediction(dst, key, local)
        require(pred.get("passes") == original.get("passes"), "different prediction replay")
        pred = original
    else:
        pred = dict(pred, sha=local)
        marker = dst / (key + ".claim")
        saved = dst / (key + ".draft")
        if marker.exists():
            require(
                marker.read_text() == local and saved.exists(),
                "conflicting or interrupted local claim",
            )
        if saved.exists():
            require(prediction(dst, key, local) == pred, "conflicting local prediction")
    codes = pred.get("passes", [None] * passes)
    require(len(codes) == passes, "missing pass")
    last = 3 if passes == 6 else -1
    try:
        decoded = study.precision.decode(codes[last])
    except Exception:
        decoded = None
    require(row["decoded"] == decoded, "wrong decoded draft")
    require(
        math.isfinite(row["inference_seconds"]) and row["inference_seconds"] >= 0, "invalid timing"
    )
    if mode == "screen":
        require(
            len(row["passes"]) == passes and row["raw"] == row["passes"][last], "wrong scored pass"
        )
    else:
        info = row["fit"]
        for stage, prefix in (("continuous", "continuous_"), ("final", "")):
            expected = study.aligned_study.decision(
                info.get(prefix + "accepted"), info.get(prefix + "unresolved", [])
            )
            require(row[stage]["decision"] == expected, "incorrect routing")
    row = dict(row, sha=local)
    dest = dst / mode / (key + ".json")
    if dest.exists():
        existing = read(dest)
        # A local replay may have spent time on inference, whereas the worker
        # only read the prediction. Preserve that timing, require all scores equal.
        if replay:
            row["inference_seconds"] = existing["inference_seconds"]
        require(row == existing, "conflicting local score")
    return pred, row


def merge(root, split, label, incoming, alternate=None):
    """Preflight the whole transfer under the scorer lock before publishing any rows.

    The caller retains the downloaded directory after transport checksum validation.
    No worker file may replace a local reservation, input, checkpoint or selection.
    """
    require(
        split in study.panel.GROUPS and label.isascii() and label.replace("-", "").isalnum(),
        "invalid run",
    )
    local, remote = equivalent(root, split, alternate)
    receipt = read(root / "reservations" / (label + "-" + split + ".json"))
    study.gated_search.validate(receipt["policy"])
    require(
        receipt == study.record(root, label, split, receipt["policy"], local), "stale local receipt"
    )
    study.authorize(root, receipt, local)
    replay = label in study.BASE
    src = incoming / label
    dst = root / "scores" / label
    require(src.resolve() != dst.resolve(), "separate incoming directory required")
    if replay:
        require(read(src / (split + ".policy")) == receipt["policy"], "wrong replay policy")
    else:
        require(
            read(src / (split + ".binding")) == dict(receipt, panel=binding(remote)),
            "wrong worker binding",
        )
    mode = "screen" if split in ("dev", "train") else "fit"
    passes = (6 if split == "dev" else 4) if receipt["arm"] == "P4" else 2
    for folder in (dst.parent, dst, dst / mode):
        study.common.folder(folder)
    with (dst / (split + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = {}
        for publish in (False, True):
            if publish:
                freeze(dst / (split + ".binding"), receipt)
            for key, sha in local.items():
                pred, row = checked_case(
                    root, src, dst, key, sha, remote[key], mode, replay, passes
                )
                fingerprint = binding([pred, row])
                if not publish:
                    hashes[key] = fingerprint
                    continue
                require(hashes[key] == fingerprint, "changed transfer")
                if not replay:
                    marker = dst / (key + ".claim")
                    if not marker.exists():
                        with marker.open("x") as stream:
                            stream.write(sha)
                    freeze(dst / (key + ".draft"), pred)
                freeze(dst / mode / (key + ".json"), row)
        freeze(
            dst / (split + ".import"),
            dict(
                local=binding(local),
                remote=binding(remote),
                receipt=binding(receipt),
                rows=binding(hashes),
                replay=replay,
            ),
        )
    study.verified_summary(root, label, split)
    return len(local)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=study.panel.GROUPS)
    parser.add_argument("hashes", type=Path, nargs="?")
    parser.add_argument("alternate", type=Path, nargs="?")
    parser.add_argument("--merge", metavar="LABEL")
    parser.add_argument("--incoming", type=Path)
    parser.add_argument("--alternate-dir", type=Path)
    os.umask(0o077)
    args = parser.parse_args()
    try:
        if args.merge:
            require(
                args.incoming is not None and args.hashes is None and args.alternate is None,
                "expected incoming directory",
            )
            print(merge(args.root, args.split, args.merge, args.incoming, args.alternate_dir))
        else:
            require(
                args.hashes is not None
                and args.alternate is not None
                and args.incoming is None
                and args.alternate_dir is None,
                "expected hashes and alternate directory",
            )
            result = verify(args.root, args.split, args.hashes, args.alternate)
            print(len(result["changes"]), result["remote"])
    except Exception as exc:
        # File exceptions and malformed payloads can contain private paths or values.
        raise SystemExit("Reconciliation failed (" + type(exc).__name__ + ")") from None
