"""One temporary CPU confirmation run per locally reserved seed.

Use only after locking the selection locally. Pass its file digest, arm and size
to prepare. Compare the returned aggregate panel and source hashes locally.
Inspect also reports the checkpoint digest when given a seed. Verify these
against the original captures, sources and checked checkpoint before reserving
on the local machine. Pass only the resulting aggregate receipt to score or base.

The receipt is a consistency check, not authentication. Use trusted transport
and one persistent workspace for the reservation. Resume only there. If lost,
account for missing rows locally as failures. Never reissue a lost reservation.
No selection file, capture manifest or training manifest belongs on this host.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re

from formacad.kernel.axial_program import require
from scripts import check_readability as check

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "scripts/temporary_test.py",
    "scripts/check_readability.py",
    "scripts/check_compositions.py",
    "formacad/data/camera.py",
    "formacad/data/programs.py",
    "formacad/data/readable.py",
    "formacad/data/private_io.py",
    "formacad/data/mesh_io.py",
    "formacad/models/program.py",
    "formacad/models/checkpoint.py",
    "formacad/eval/readability.py",
    "formacad/eval/programs.py",
    "formacad/kernel/program.py",
    "formacad/kernel/deadline.py",
    "formacad/kernel/axial_program.py",
    "formacad/solvers/program_fit.py",
    "formacad/solvers/surface_fit.py",
    "formacad/solvers/tool_rays.py",
    "formacad/solvers/stock_family.py",
)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_hashes():
    return {name: check.digest(ROOT / name) for name in SOURCES}


def _choice(selection, arm, count):
    require(
        isinstance(selection, str) and re.fullmatch("[0-9a-f]{64}", selection),
        "selection digest required",
    )
    require(arm in ("A", "B", "C6", "C12") and count in (96000, 192000), "invalid locked selection")
    return dict(selection=selection, arm=arm, count=count)


def evidence(selection, arm, count, seed, panel, weights):
    require(seed in (None, *check.metrics.SEEDS), "unknown confirmation seed")
    require((weights is None) == (seed is None), "inconsistent checkpoint binding")
    return dict(
        **_choice(selection, arm, count),
        seed=seed,
        panel=digest_json(panel),
        sources=digest_json(source_hashes()),
        weights=weights,
    )


def _directory(root, *parts):
    path = root.joinpath(*parts)
    require(path.resolve() == path, "redirected working directory")
    check.folder(path)
    require(
        path.is_dir() and not any(p.is_symlink() for p in path.iterdir()),
        "unsafe working directory",
    )
    return path


def _prepare(root, workers):
    jobs = ((root, *part) for part in check.plan("test"))
    for _ in check.pooled(check.prepare_one, jobs, workers, check.warm):
        pass


def _once(job):
    """Persist the attempt before scorer entry, including across abrupt loss.

    A worker that dies before the ordinary claim is written still consumes
    the attempt. Restore its claim on resume so prediction records a failure.
    """
    _, output, key, sha, _, _ = job
    marker = output.parent / ("." + output.name + ".attempts") / key
    claim = output / (key + ".claim")
    try:
        stream = marker.open("x")
    except FileExistsError:
        require(marker.read_text() == sha, "changed attempt")
        if not claim.exists():
            with claim.open("x") as stream:
                stream.write(sha)
    else:
        with stream:
            stream.write(sha)
            stream.flush()
            os.fsync(stream.fileno())
        fd = os.open(marker.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    if claim.exists():
        require(claim.read_text() == sha, "changed claim")
    return check.score_one(job)


def _reserve(scores, name, receipt):
    """Bind the persistent output before dispatch. Never recreate a lost run."""
    output = scores / name
    marker = scores / (name + ".receipt")
    if marker.exists():
        require(output.is_dir(), "lost reserved output")
    else:
        require(not output.exists() or not any(output.iterdir()), "unbound existing results")
    output = _directory(scores, name)
    if name != "base-test":
        attempts = "." + name + ".attempts"
        require(not marker.exists() or (scores / attempts).is_dir(), "lost attempt records")
        _directory(scores, attempts)
    check.freeze(marker, receipt)
    return output


def run(root, action, workers, arm, count, selection, seed=None, receipt=None):
    require(workers > 0 and action in ("prepare", "inspect", "score", "base"), "unexpected command")
    require(seed is None or seed in check.metrics.SEEDS, "unknown confirmation seed")
    require(action == "inspect" or (seed is not None) == (action == "score"), "wrong seed argument")
    require((receipt is not None) == (action in ("score", "base")), "wrong receipt argument")
    choice = _choice(selection, arm, count)
    root = root.resolve(strict=True)
    require(not any((p / ".git").exists() for p in (root, *root.parents)), "private root required")
    panel = _directory(root, "eval", "panel")
    scores = _directory(root, "scores")
    check.freeze(scores / "confirmation.selection", choice)
    name = (check.label(arm, count, seed) if seed is not None else "base") + "-test"
    lock = name if action in ("score", "base") else action
    with (scores / (lock + ".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action == "prepare":
            _prepare(root, workers)
        seal = {k: check.digest(panel / (k + ".npz")) for k in sorted(check.panel_names("test"))}
        checkpoint = None
        passes = None
        if seed is not None:
            checkpoint = _directory(root, "models") / (check.label(arm[0], count, seed) + ".pt")
            passes = int(arm[1:]) if arm.startswith("C") else None
        record = evidence(
            selection, arm, count, seed, seal, check.digest(checkpoint) if checkpoint else None
        )
        if action in ("prepare", "inspect"):
            return record
        require(receipt == digest_json(record), "missing or mismatched local reservation")
        output = _reserve(scores, name, receipt)
        bank = None
        if action == "base":
            _directory(root, "train")
            require(
                not (root / "eval" / "retrieval-test.json").is_symlink(), "redirected retrieval"
            )
            bank = check.retrieve(root, seal, "test")
            require(set(bank) == set(seal) and all(bank.values()), "incomplete retrieval")
        # score_one reopens durable claims before inference. A claim with no
        # saved draft becomes a failed attempt. Its native calls retain the
        # evaluator's process deadlines for prediction, fitting and grading.
        jobs = (
            (root, output, key, sha, True, bank[key] if bank else None) for key, sha in seal.items()
        )
        rows = check.pooled(
            _once if checkpoint else check.score_one,
            jobs,
            workers,
            check.initialize,
            (checkpoint, passes),
        )
        completed = sum(1 for _ in rows)
        require(completed == len(seal), "incomplete confirmation")
        return dict(completed=completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("prepare", "inspect", "score", "base"))
    parser.add_argument("workers", type=int)
    parser.add_argument("--arm", required=True, choices=("A", "B", "C6", "C12"))
    parser.add_argument("--count", required=True, type=int, choices=(96000, 192000))
    parser.add_argument("--selection", required=True, help="SHA-256 of locked local selection")
    parser.add_argument("--seed", type=int, choices=check.metrics.SEEDS)
    parser.add_argument("--receipt", help="aggregate from durable local reservation")
    args = parser.parse_args()
    check.disable_crash_dumps()
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print(json.dumps(run(**vars(args)), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
