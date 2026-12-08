"""One-shot confirmation reservation and local evidence intake.

Reserve after locking selection and before dispatch. Supply --seed for learned
runs. Omit it to reserve controls, then import those with import_controls.py
--split test. Reserve prints an opaque receipt once. Never redispatch it, and
never run the original local final command for a reserved seed. An interruption
does not release claims.

For a learned seed, sync can import complete triplets from INCOMING/NAME-test
while scoring is underway. Finish requires all cases. Abandon is terminal and
counts missing cases as failed, retaining partial evidence. These commands do
not call the model on any test capture.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path

from formacad.kernel.axial_program import require
from scripts import check_readability as check, import_development as intake


def details(root, seed, *, verify=False):
    from scripts import temporary_test

    selection = root / "eval" / "selection.json"
    choice = check.locked(root) if verify else check.read_unique(selection)
    arm, count = choice["winner"], choice["count"]
    name = "base"
    weights = None
    if seed is not None:
        require(seed in check.metrics.SEEDS, "unknown confirmation seed")
        name = check.label(arm, count, seed)
        weights = check.digest(check.checked_model(root, arm, count, seed))
    seal = check.sealed(root, "test")
    evidence = temporary_test.evidence(check.digest(selection), arm, count, seed, seal, weights)
    token = temporary_test.digest_json(evidence)
    return name, choice, seal, dict(evidence=evidence, receipt=token)


def marker(root, name):
    return root / "eval" / (name + "-reserved.json")


def reserve(root, seed):
    name, choice, seal, record = details(root, seed, verify=True)
    check.check_split(root, choice["count"])
    dest = root / "eval" / name / "test"
    require(not dest.exists(), "test output already exists")
    # Exclusive durable claim. Even an interrupted reservation cannot silently
    # issue a second token. The sentinel also blocks the ordinary local scorer.
    with marker(root, name).open("x") as stream:
        json.dump(record, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    if seed is not None:
        check.folder(dest)
        check.freeze(dest / "binding.json", dict(reserved=record["receipt"]))
        for key, sha in seal.items():
            (dest / (key + ".claim")).write_text(sha)
    return record["receipt"]


def reservation(root, seed):
    info = details(root, seed)
    name, _, _, record = info
    require(check.read_unique(marker(root, name)) == record, "changed or unreserved confirmation")
    return info


def validate(meta, sha, row, draft):
    raw = draft["raw"]
    failure = {"failure": draft["failure"]} if "failure" in draft else {}
    require(draft == dict(sha=sha, raw=raw, **failure), "different confirmation draft")
    expected = {k: v for k, v in meta.items() if k != "truth"}
    require(
        expected["panel"] in ("test", "held", "audit10", "audit30", "extra10", "extra30"),
        "test only",
    )
    final = row["drafts"]["f"]
    fit = row["fit"]
    scores = row["scores"]
    require(
        set(scores) == set("ef")
        and row
        == dict(
            **expected, sha=sha, drafts=dict(e=raw, f=final), fit=fit, scores=scores, **failure
        ),
        "different confirmation row",
    )
    json.dumps(row, allow_nan=False)
    require(
        type(fit["accepted"]) is bool and type(fit["fit_accepted"]) is bool,
        "invalid verifier flags",
    )
    require((final != raw) == fit["fit_accepted"], "unexplained draft change")
    if raw is None:
        require(not fit["accepted"], "missing draft returned")
    else:
        require(not failure, "failure with raw draft")
    if "failure" in fit:
        require(not fit["accepted"], "failed fit returned")
    for arm, code in (("e", raw), ("f", final)):
        intake.validate_score(meta["truth"], code, scores[arm])
    if final == raw:
        require(scores["e"] == scores["f"], "unchanged draft rescored differently")
    else:
        require(
            fit["final"] == fit["trial"] < min(fit["initial"], fit["pose_only"])
            and fit["final_mean"]
            == fit["trial_mean"]
            <= min(fit["initial_mean"], fit["pose_only_mean"]),
            "ungated fit",
        )
        require(check.study.errors(raw, final) is not None, "changed feature structure")


def lost(meta, sha):
    failure = "interrupted"
    draft = dict(sha=sha, raw=None, failure=failure)
    row = dict(
        **{k: v for k, v in meta.items() if k != "truth"},
        sha=sha,
        failure=failure,
        drafts=dict(e=None, f=None),
        fit=dict(accepted=False, fit_accepted=False, failure=failure),
        scores=dict(e=check.metrics.empty(), f=check.metrics.empty()),
    )
    return row, draft


def copy_case(root, dest, incoming, key, sha, abandon):
    path = incoming / (key + ".json")
    local = dest / path.name
    require(local.with_suffix(".claim").read_text() == sha, "missing local reservation")
    claim = path.with_suffix(".claim")
    prediction = path.with_suffix(".draft")
    complete = all(p.is_file() for p in (claim, prediction, path))
    if local.exists():
        if complete:
            require(
                claim.read_text() == sha
                and intake.small(local) == intake.small(path)
                and intake.small(local.with_suffix(".draft")) == intake.small(prediction),
                "conflicting confirmation replay",
            )
        return True
    if not complete and not abandon:
        return False
    meta, _, _ = check.read(root, key, sha, target=False)
    if complete:
        require(
            not claim.is_symlink() and claim.stat().st_size == 64 and claim.read_text() == sha,
            "different remote claim",
        )
        row, draft = intake.small(path), intake.small(prediction)
    else:
        # Keep unfinished material separate from the zero-credit accounting row.
        partial = dest / "incomplete"
        check.folder(partial)
        for p in (prediction, path):
            if p.exists():
                check.freeze(partial / p.name, intake.small(p))
        row, draft = lost(meta, sha)
    validate(meta, sha, row, draft)
    check.freeze(local.with_suffix(".draft"), draft)
    check.freeze(local, row)
    return True


def collect(root, incoming, seed, action):
    require(seed is not None, "use import_controls.py --split test for base")
    require(action in ("sync", "finish", "abandon"), "unknown intake action")
    name, choice, seal, record = reservation(root, seed)
    folder = incoming / (name + "-test")
    receipt = incoming / (name + "-test.receipt")
    # Total loss before the first transfer can still be counted as failure.
    if action != "abandon" or folder.exists() or receipt.exists():
        require(intake.small(receipt) == record["receipt"], "wrong remote reservation")
    dest = root / "eval" / name / "test"
    end = dest / "closed.json"
    if end.exists():
        require(check.read_unique(end)["action"] == action, "reservation already closed")
    if action == "abandon":
        check.freeze(dest / "abandoned.json", dict(terminal=True))
    else:
        require(not (dest / "abandoned.json").exists(), "abandonment already started")
    completed = 0
    for key, sha in seal.items():
        if action == "sync" and (dest / (key + ".json")).is_file():
            completed += 1
            continue
        completed += copy_case(root, dest, folder, key, sha, action == "abandon")
    if action == "sync":
        return dict(received=completed, total=len(seal))
    require(completed == len(seal), "incomplete confirmation")
    check.freeze(end, dict(action=action, receipt=record["receipt"]))
    binding = dest / "binding.json"
    if binding.exists() and check.read_unique(binding) == dict(reserved=record["receipt"]):
        binding.unlink()
    # Every single prediction, fit and grade is already durable. The unchanged
    # local scorer takes only its cached-row branch and verifies all denominators.
    check.score(root, "test", 1, choice["winner"], choice["count"], seed)
    stats = check.verified(root, name, "test")
    return dict(rows=completed, test=stats["test"])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("incoming", type=Path)
    parser.add_argument("action", choices=("reserve", "sync", "finish", "abandon"))
    parser.add_argument("--seed", type=int, choices=check.metrics.SEEDS)
    args = parser.parse_args()
    check.disable_crash_dumps()
    os.umask(0o077)
    root = args.root.resolve()
    check.folder(root / "eval")
    with (root / "eval" / f"confirmation-{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "reserve":
            print(reserve(root, args.seed))
        else:
            print(json.dumps(collect(root, args.incoming, args.seed, args.action), sort_keys=True))


if __name__ == "__main__":
    main()
