"""Keep stored weights local. Transfer only ordered synthetic CAD predictions.

Both hosts independently generate the same scans. Check the digest locally
before dispatch. The wire format excludes labels, camera data, manifests,
checkpoint metadata, failure messages and paths. No inference on the worker.
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from formacad.kernel import program
from scripts import robust_study as study

require = study.require


def safe(passes):
    if passes is None:
        return None
    require(isinstance(passes, list) and len(passes) == 2, "expected P2 predictions")
    for code in passes:
        if code is None:
            continue
        require(isinstance(code, list) and 0 < len(code) <= 64, "invalid program")
        for row in code:
            require(
                isinstance(row, list) and 0 < len(row) <= 16 and row[0] in program.SPEC,
                "unknown operation",
            )
            for x in row[1:]:
                require(
                    (type(x) in (float, int) and math.isfinite(x))
                    or (isinstance(x, str) and x in WORDS),
                    "unexpected nonnumeric argument",
                )
    return passes


WORDS = {"top", "bottom", "left", "right", "front", "back", "x", "y", "z"}


def predict(job):
    root, folder, batch = job
    for key, sha in batch:
        _, obs, _ = study.detail_panel.read(root, key, sha)
        study.prior.once(folder / key, sha, obs)


def batches(items, n):
    for start in range(0, len(items), n):
        yield items[start : start + n]


def export(root, label, split, remote, workers):
    from concurrent.futures import ProcessPoolExecutor

    receipt = study.common.read_unique(root / "reservations" / (label + "-" + split + ".json"))
    inputs = study.seal(root, split)
    require(
        remote == receipt["panel"] == study.detail_panel.binding(inputs),
        "regenerated panel mismatch",
    )
    require(
        receipt == study.record(root, label, split, receipt["policy"], inputs),
        "changed reservation",
    )
    require(label in study.BASE, "only frozen P2 models")
    folder = root / "scores" / label
    study.common.folder(folder)
    study.common.freeze(folder / (split + ".binding"), receipt)
    missing = [(k, v) for k, v in inputs.items() if not (folder / (k + ".draft")).exists()]
    if missing:
        with ProcessPoolExecutor(
            workers,
            initializer=study.initialize,
            initargs=(root / "models" / (label + ".pt"), False),
        ) as pool:
            for batch in batches(missing, 16 * workers):
                study.common.cool()
                list(pool.map(predict, [(root, folder, b) for b in batches(batch, 16)]))
    rows = []
    for key, sha in inputs.items():
        prediction = study.common.read_unique(folder / (key + ".draft"))
        require(
            prediction["sha"] == sha == (folder / (key + ".claim")).read_text(),
            "changed prediction",
        )
        rows.append(safe(prediction.get("passes")))
    print(json.dumps(rows, allow_nan=False))


def replay(root, label, split, policy, workers):
    require(label in study.BASE, "only frozen P2 models")
    study.gated_search.validate(policy)
    inputs = study.seal(root, split)
    rows = json.load(sys.stdin)
    require(len(rows) == len(inputs), "incomplete predictions")
    folder = root / "scores" / label
    mode = "screen" if split in ("dev", "train") else "fit"
    for p in (folder.parent, folder, folder / mode):
        study.common.folder(p)
    study.common.freeze(folder / (split + ".policy"), policy)
    for (key, sha), passes in zip(inputs.items(), rows, strict=True):
        marker = folder / (key + ".claim")
        if not marker.exists():
            with marker.open("x") as stream:
                stream.write(sha)
        require(marker.read_text() == sha, "changed input")
        study.common.freeze(
            folder / (key + ".draft"),
            dict(sha=sha, passes=safe(passes)) if passes else dict(sha=sha, failure="absent"),
        )
    jobs = ((root, folder, k, v, mode, policy, 2) for k, v in inputs.items())
    for _ in study.common.pooled(study.evaluate, jobs, workers, study.common.warm):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["export", "replay"])
    parser.add_argument("label", choices=study.BASE)
    parser.add_argument("split", choices=study.panel.GROUPS)
    parser.add_argument("--remote")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--policy", default=json.dumps(study.EMPTY))
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "export":
        export(args.root, args.label, args.split, args.remote, args.workers)
    else:
        replay(args.root, args.label, args.split, json.loads(args.policy), args.workers)
