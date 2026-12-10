"""Fresh Gen-59 a–d controls on the 2,000 primary scans, after selection.

Local: authorize, then score locally or pass just the printed token to
score --temporary --token TOKEN on a synthetic worker. Copy its ladder
directory back and run import --incoming PATH on the original host.
Optional --cache reads the lossless paired training cache on a temporary host.
No training manifest or learned checkpoint is needed there. Verification trusts
the operator for remote execution, redoes retrieval, checks every typed score
and repeats the complete control computation for three fixed cases locally.
"""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np

from formacad.data import camera, readable
from formacad.eval import geometry_v3, programs, scan_frame
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from scripts import (
    cache_training as cache,
    calibrate_geometry,
    check_detail,
    check_readability as common,
    detail_panel as panel,
)

BANK = 96000
COUNT = 2000
FIELDS = ("executable", "exact", "complete", "geometry", "geometry3", "geometry_v3")
BASELINES = "abcd"
SPOTS = (0, 999, 1999)


def keys():
    return [panel.key("test", i) for i in range(COUNT)]


def source():
    root = Path(__file__).resolve().parents[1]
    files = [
        *root.joinpath("formacad").rglob("*.py"),
        *(
            root / "scripts" / (s + ".py")
            for s in (
                "aligned_controls",
                "aligned_panel",
                "cache_training",
                "check_compositions",
                "check_readability",
                "detail_panel",
            )
        ),
    ]
    return panel.binding({str(f.relative_to(root)): common.digest(f) for f in files})


def ticket(seal, bank):
    require(set(seal) == set(keys()), "incomplete primary panel")
    return panel.binding(dict(panel=panel.binding(seal), bank=bank, source=source()))


def authorization(root, create=False):
    selection = common.read_unique(root / "selection.json")
    require(
        selection.get("arm") in ("P2", "P3", "P2+DN", "AR")
        and selection.get("policy")
        and not selection.get("needs_extension", True),
        "lock selection before controls",
    )
    controls = calibrate_geometry.verified(root / "controls")
    audit = common.read_unique(root / "split.json")
    full = common.read_unique(root / "test.json")
    bank = check_detail.train_digest(root, BANK)
    require(audit["test"] == panel.binding(full) and audit[str(BANK)] == bank, "unverified split")
    seal = {k: full[k] for k in keys()}
    record = dict(
        token=ticket(seal, bank),
        selection=panel.binding(selection),
        calibration=controls["binding"],
    )
    path = root / "ladder-authorization.json"
    if create:
        common.freeze(path, record)
    require(common.read_unique(path) == record, "changed authorization")
    return seal, record["token"]


def shard(root, start, packed):
    if packed is None:
        raw = readable._path(root / "train", start).read_bytes()
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            arrays = {k: data[k] for k in ("program", *camera.CAMERA_FIELDS)}
        digest = hashlib.sha256(raw).digest()
    else:
        blob = (packed / f"shard-{start:06d}.zst").read_bytes()
        stamp = cache.HEADER.unpack_from(blob, 32)[2:5]
        digest, _, _ = cache.inspect(blob, stamp)
        poses = [cache.decode(blob, np.full(cache.BATCH, j), stamp) for j in (0, 1)]
        arrays = {
            k: np.stack([pose[k] for pose in poses], axis=1)
            for k in ("program", *camera.CAMERA_FIELDS)
        }
        # Authenticate the reconstructed NPZ bytes too. Never rely on a claimed source digest.
        raw = BytesIO()
        np.savez(raw, **arrays)
        require(hashlib.sha256(raw.getbuffer()).digest() == digest, "changed packed shard")
    require(arrays["program"].shape == (64, 2), "missing training pose")
    return digest, {k: a.reshape((-1, *a.shape[2:])) for k, a in arrays.items()}


def update(q, centers, best, found, views):
    # Same 8x8 descriptor as Gen-58. Accumulate distances in float64 to make
    # almost-tied retrieval stable across BLAS implementations. First pose wins ties.
    x = common.describe(views).astype(np.float64)
    dist = np.einsum("ij,ij->i", x, x) - 2 * (q @ x.T)
    winners = dist.argmin(axis=1)
    values = dist[np.arange(len(q)), winners]
    for j in np.flatnonzero(values < best):
        i = winners[j]
        code = json.loads(views["program"][i])
        move = np.asarray(code[-1][1:]) + centers[j] - views["center_mm"][i]
        found[j] = code[:-1] + [["move", *move.tolist()]]
        best[j] = values[j]


def retrieve(root, seal, token, packed=None):
    queries, centers = [], []
    for k in keys():
        _, obs, _ = panel.read(root, k, seal[k])
        queries.append(common.describe(obs))
        centers.append(obs["center_mm"])
    q = np.vstack(queries).astype(np.float64)
    best = np.full(COUNT, np.inf)
    found = [None] * COUNT
    hashes = hashlib.sha256()
    for start in range(0, BANK, 64):
        if start % 1024 == 0:
            common.cool()
        digest, views = shard(root, start, packed)
        hashes.update(digest)
        update(q, centers, best, found, views)
    require(ticket(seal, hashes.hexdigest()) == token, "source, training or capture mismatch")
    require(all(found), "missing retrieval")
    return dict(zip(keys(), found, strict=True))


def fixed(obs):
    try:
        box = programs.box(obs)
    except (ValueError, RuntimeError):
        box = None
    return dict(a=programs.FIXED, b=box)


def evaluate(truth, obs, target, nearest):
    try:
        rule = deadline.bounded(90, programs.rules, common.stock_family, common.pool64(obs))
    except (TimeoutError, RuntimeError):
        rule = None
    drafts = dict(**fixed(obs), c=nearest, d=rule)
    scores = {}
    for arm, code in drafts.items():
        try:
            scores[arm] = deadline.bounded(150, geometry_v3.grade, truth, code, target)
        except (RuntimeError, TimeoutError) as exc:
            scores[arm] = dict.fromkeys(FIELDS, 0)
            scores[arm]["failure"] = type(exc).__name__
    return dict(drafts=drafts, scores=scores)


def small(path):
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= 262144,
        "invalid control file",
    )
    return common.read_unique(path)


def worker(job):
    root, k, sha, nearest = job
    path = root / "ladder" / (k + ".json")
    if not path.exists():
        common.cool()
        meta, obs, target = panel.read(root, k, sha)
        require(meta["panel"] == "test" and meta["truth"] is not None, "wrong panel")
        common.freeze(path, dict(sha=sha, **evaluate(meta["truth"], obs, target, nearest)))
    row = small(path)
    require(row["sha"] == sha and row["drafts"]["c"] == nearest, "changed control inputs")
    return row


def validate(truth, obs, sha, nearest, row):
    drafts, scores = row["drafts"], row["scores"]
    require(row == dict(sha=sha, drafts=drafts, scores=scores), "wrong capture")
    require(set(scores) == set(drafts) == set(BASELINES), "missing control")
    require(
        drafts == dict(**fixed(obs), c=nearest, d=drafts["d"]),
        "changed fixed, box or retrieval draft",
    )
    json.dumps(row, allow_nan=False)
    for k, score in scores.items():
        require(
            set(FIELDS)
            <= score.keys()
            <= set(FIELDS) | {"failure", "geometry_failure", "typed_failure"},
            "invalid score schema",
        )
        require(
            all(type(score[f]) is int and score[f] in (0, 1) for f in FIELDS), "nonbinary result"
        )
        require(
            score["complete"] <= score["exact"] <= score["executable"]
            and score["geometry"] <= score["geometry3"] <= score["executable"]
            and score["geometry_v3"] <= score["executable"],
            "inconsistent result",
        )
        if score["executable"]:
            try:
                diff = scan_frame.errors(truth, drafts[k])
            except (ValueError, RuntimeError):
                diff = None
            require(
                score["exact"] == int(diff is not None)
                and (not score["complete"] or scan_frame.close(diff)),
                "wrong typed result",
            )
        if drafts[k] is None:
            require(not score["executable"], "absent draft earned credit")


def summary(rows, token):
    require(len(rows) == COUNT, "incomplete control results")
    totals = {}
    for arm in BASELINES:
        counts = Counter()
        for row in rows:
            counts.update({k: row["scores"][arm][k] for k in FIELDS})
        totals[arm] = dict(n=COUNT, **counts)
    return dict(token=token, binding=panel.binding(rows), totals=totals)


def score(root, workers, token=None, packed=None):
    if token is None:
        seal, token = authorization(root)
    else:
        seal = {k: common.digest(root / "panel" / (k + ".npz")) for k in keys()}
    output = root / "ladder"
    common.folder(output)
    found = retrieve(root, seal, token, packed)
    common.freeze(output / "token.json", token)
    jobs = ((root, k, seal[k], found[k]) for k in keys())
    rows = list(common.pooled(worker, jobs, workers, common.warm))
    result = summary(rows, token)
    common.freeze(output / "summary.json", result)
    return result["totals"]


def ingest(root, incoming):
    seal, token = authorization(root)
    require(small(incoming / "token.json") == token, "wrong control reservation")
    found = retrieve(root, seal, token)
    rows = []
    common.warm()
    for i, k in enumerate(keys()):
        row = small(incoming / (k + ".json"))
        meta, obs, target = panel.read(root, k, seal[k])
        validate(meta["truth"], obs, seal[k], found[k], row)
        if i in SPOTS:
            common.cool()
            replay = evaluate(meta["truth"], obs, target, found[k])
            require(replay["scores"] == row["scores"], "local control replay differs")
        rows.append(row)
    result = summary(rows, token)
    require(result == small(incoming / "summary.json"), "changed incoming tally")
    directory = root / "ladder"
    common.folder(directory)
    common.freeze(directory / "token.json", token)
    for k, row in zip(keys(), rows, strict=True):
        common.freeze(directory / (k + ".json"), row)
    common.freeze(directory / "summary.json", result)
    common.freeze(root / "ladder-verified.json", result)
    return result["totals"]


def verified(root):
    seal, token = authorization(root)
    directory = root / "ladder"
    rows = [small(directory / (k + ".json")) for k in keys()]
    require(
        all(row["sha"] == seal[k] for k, row in zip(keys(), rows, strict=True)), "changed capture"
    )
    result = summary(rows, token)
    require(
        small(directory / "token.json") == token
        and result == small(directory / "summary.json") == small(root / "ladder-verified.json"),
        "unverified control results",
    )
    return result["totals"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("authorize", "score", "import", "verify"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--temporary", action="store_true")
    parser.add_argument("--token")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--incoming", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    require(
        not any((p / ".git").exists() for p in (root, *root.parents)), "private directory required"
    )
    require(
        args.workers > 0
        and (args.token is not None) == args.temporary
        and (not args.temporary or args.action == "score")
        and (args.cache is None or args.temporary),
        "temporary scoring requires the aggregate token",
    )
    if args.action == "authorize":
        print(authorization(root, True)[1])
    elif args.action == "score":
        print(json.dumps(score(root, args.workers, args.token, args.cache), sort_keys=True))
    elif args.action == "import":
        print(json.dumps(ingest(root, args.incoming or root / "ladder"), sort_keys=True))
    else:
        print(json.dumps(verified(root), sort_keys=True))


if __name__ == "__main__":
    main()
