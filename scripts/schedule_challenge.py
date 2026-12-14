"""Local Gen-62 schedule decision. Never fit a second policy on challenger results.

Run 'plan' after both development gates. Training is RunPod-only. Never upload
prior checkpoints or manifests. Train additional T1 seeds only for a winning T1.
Before a continuation, use 'replica' to compare a newly regenerated parent copied
back from the worker. Use train_detail --gen59 --defects --count 192000
--presentations 2400000 --continue-from on the worker only after an exact match.
Predict the first continuation locally via predict_specialist, then run 'dev'.
Continue the remaining seeds only on a pass. Use 'skip' for a documented untested
Rule 9, 'omit' for a budget-limited seed count and 'confirm' for the locked fits.
"""

import argparse
import fcntl
import math
import os
from pathlib import Path
import time

from scipy.stats import binomtest
import torch

from formacad.eval import return_policy
from formacad.kernel.axial_program import require
from scripts import (
    aperture_predict as raw,
    check_detail,
    check_readability as common,
    detail_panel,
    select_specialist,
    specialist_study as study,
    train_decoders,
    train_detail,
)

T1 = tuple(raw.T1[:-4] + str(seed) for seed in range(6100, 6103))
BASE = (*raw.BASE, *T1)
LABELS = (*BASE, *("continued-" + label for label in BASE))


def family(original):
    return T1 if original["rule10"]["passed"] else raw.BASE


def rule9(before, after):
    """Pair by capture digest, preserving a zero for every failed fit."""
    require(before.keys() == after.keys() and len(before) == 1000, "unpaired development panel")
    require(all(v in (0, 1) for r in (before, after) for v in r.values()), "invalid completion")
    gains = sum(after[k] > before[k] for k in before)
    losses = sum(after[k] < before[k] for k in before)
    n = gains + losses
    p = float(binomtest(gains, n, alternative="greater").pvalue) if n else 1.0
    return dict(
        n=len(before),
        before=sum(before.values()),
        after=sum(after.values()),
        gains=gains,
        losses=losses,
        gain_pp=(gains - losses) / 10,
        p=p,
        passed=gains - losses >= 15 and p <= 0.05,
    )


def plan(root, original, *, create=False):
    """Keep the original pool, panel, selected specialist and policies immutable."""
    directory = root / "schedule"
    paths = (
        __file__,
        Path(__file__).with_name("predict_specialist.py"),
        select_specialist.__file__,
        train_detail.__file__,
        train_decoders.__file__,
        return_policy.__file__,
    )
    source = detail_panel.binding(
        [study.development_source(), *(common.digest(Path(p)) for p in paths)]
    )
    value = dict(
        original=original,
        code=source,
        training=check_detail.train_digest(root, 192000),
        challenger="continued-" + family(original)[0],
    )
    path = directory / "parents.json"
    if create:
        common.folder(directory)
        if not path.exists():
            require(
                not (root / "predictions" / value["challenger"] / "dev.receipt").exists(),
                "challenger already evaluated",
            )
            for group, labels in select_specialist.FAMILIES.items():
                scores = common.read_unique(root / "gates" / (group + ".json"))["seeds"]
                for label in labels:
                    rows = study.rows_for(root, label, "dev", "replay")
                    require(
                        select_specialist.decide(rows, original["policies"][label])
                        == scores[label],
                        "parent development result changed",
                    )
        common.freeze(path, value)
    require(path.is_file(), "run the schedule plan before challenging the parent")
    require(common.read_unique(path) == value, "parent schedule changed")
    return value


def validate_schedule(summary, parent_digest):
    continued = parent_digest is not None
    peak = 0.000175 if continued else 0.00035
    require(
        summary["schedule"] == "warmup-cosine-zero"
        and summary.get("parent_sha256") == parent_digest
        and summary.get("earlier_presentations", 0) == (2400000 if continued else 0)
        and summary.get("peak_lr", 0.00035) == peak
        and summary["steps"] == 37500
        and summary["supervised_states"] == 2400000,
        "wrong continuation or training schedule",
    )
    history = summary["history"]
    require(
        [r["step"] for r in history]
        == [1, *range(train_decoders.PERIOD, 37501, train_decoders.PERIOD)]
        and all(
            math.isclose(r["lr"], train_detail.cosine_rate(r["step"], 37500, peak), rel_tol=1e-10)
            for r in history
        ),
        "incorrect learning-rate trace",
    )


def tensor_comparison(left, right):
    """Compare raw tensor bytes, including the sign of floating-point zero."""
    keys = left.keys() | right.keys()
    require(keys, "empty state")
    different = 0
    for key in keys:
        a, b = left.get(key), right.get(key)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            different += 1
        elif not torch.equal(
            a.contiguous().reshape(-1).view(torch.uint8),
            b.contiguous().reshape(-1).view(torch.uint8),
        ):
            different += 1
    return dict(tensors=len(keys), different=different, same_weights=different == 0)


def replica(root, label, frozen, parent, *, create=False):
    """Bind the two different archive hashes to one exact state and training trace."""
    require(label in family(frozen["original"]), "replica outside selected family")
    path = root / "models" / (label + ".pt")
    copy = root / "schedule/replicas" / path.name
    receipt = copy.with_suffix(".receipt")
    require(copy.is_file() and (create or receipt.exists()), "missing replica authorization")
    digest = common.digest(copy)
    require(parent == common.digest(path), "wrong stored parent")

    def read(source):
        # The checkpoint includes volatile timing, GPU and cooling telemetry.
        # Validate its full schema first, then compare the serialized state itself.
        raw.load_model(source, label, "cpu", training_digest=frozen["training"])
        record = torch.load(source, weights_only=True, map_location="cpu")
        summary = record["summary"]
        validate_schedule(summary, None)
        history = [
            [row[k] for k in ("step", "attempt", "block_steps", "lr", "loss")]
            for row in summary["history"]
        ]
        return record["weights"], (summary["seed"], summary["microbatch"], history)

    left, before = read(path)
    right, after = read(copy)
    require(parent == common.digest(path) and digest == common.digest(copy), "changed replica")
    proof = dict(
        parent=parent,
        replica=digest,
        schedule=detail_panel.binding(frozen),
        same_history=before == after,
        **tensor_comparison(left, right),
    )
    if create:
        common.freeze(receipt, proof)
    require(common.read_unique(receipt) == proof, "replica receipt changed")
    return proof


def checkpoint(root, label, frozen, known, replicas=None):
    path = root / "models" / (label + ".pt")
    require(path.is_file() and path.with_suffix(".json").is_file(), "missing required model")
    base = label.removeprefix("continued-")
    require(base == label or base in known, "unverified continuation parent")
    digest = common.digest(path)
    model = raw.load_model(path, label, "cpu", training_digest=frozen["training"])
    summary = common.read_unique(path.with_suffix(".json"))
    parent = known[base] if base != label else None
    if parent and (summary.get("parent_sha256") != parent or base in frozen["original"]["models"]):
        proof = replica(root, base, frozen, parent)
        require(proof["same_history"] and proof["same_weights"], "nonidentical parent replica")
        parent = proof["replica"]
        if replicas is not None:
            replicas[base] = proof
    validate_schedule(summary, parent)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(
        summary["parameters"] == count
        and count + frozen["original"]["head_parameters"] <= 8000000
        and common.digest(path) == digest,
        "invalid added checkpoint",
    )
    return digest


def authorize_dev(root, label, original=None):
    require(not (root / "selection.json").exists(), "development closed")
    if original is None:
        original = select_specialist.parents(root)
    frozen = plan(root, original)
    require(label == frozen["challenger"], "only the first continuation may challenge")
    decision = root / "schedule/rule9.json"
    if decision.exists():
        require(common.read_unique(decision)["tested"], "untested decision already locked")
    return frozen, checkpoint(root, label, frozen, original["models"])


def config(root, label, split, policy, source, specialist):
    inputs, proof = study.inputs_for(root, label, split)
    return inputs, dict(
        stage="fits",
        split=split,
        proof=proof,
        inputs=detail_panel.binding(inputs),
        study=source,
        numeric=policy["numeric"],
        policy=policy,
        weights=specialist,
    )


def fit(root, label, inputs, settings, workers):
    """Use exactly the existing per-case fitter, timeout and confirmation claims."""
    require(workers > 0, "positive worker count required")
    start = time.monotonic()
    split = settings["split"]
    folder = root / "fits" / label
    common.folder(folder)
    probe = common.read_unique(root / "specialist/probe.json")
    weights = root / "specialist" / (probe["selected"] + ".pt")
    require(common.digest(weights) == settings["weights"], "wrong classifier")
    with (folder / (split + ".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        common.freeze(folder / (split + ".receipt"), settings)
        jobs = ((root, label, k, v, settings, settings["proof"]) for k, v in inputs.items())
        for _ in common.pooled(study.evaluate, jobs, workers, study.initialize, (weights,)):
            pass
        hashes = {k: common.digest(folder / (k + ".json")) for k in inputs}
        common.freeze(folder / (split + ".hashes"), hashes)
        rows = (
            study.rows_for(root, label, split)
            if split != "dev"
            else (common.read_unique(folder / (k + ".json")) for k in inputs)
        )
        failures = sum(bool(r.get("failure")) for r in rows)
        timing = folder / (split + ".time")
        if not timing.exists():
            common.freeze(timing, dict(seconds=time.monotonic() - start, failures=failures))
        print(split, len(inputs), common.read_unique(timing), flush=True)


def challenge(root, frozen, digest, *, workers=None):
    """Recount the sign test from verified parent replay and challenger fits."""
    original = frozen["original"]
    parent, label = family(original)[0], frozen["challenger"]
    policy = original["policies"][parent]
    path = root / "schedule/rule9.json"
    if not path.exists():
        require(workers is not None, "score the first continuation before selection")
        require(
            not any(
                (root / "models" / ("continued-" + m + ".pt")).exists()
                for m in family(original)[1:]
            ),
            "additional continuation before the first-seed decision",
        )
    inputs, settings = config(
        root, label, "dev", policy, detail_panel.binding(frozen), original["specialist"]
    )
    proof = settings["proof"]
    require(
        proof["weights"] == digest
        and proof["predictor"] == original["predictor"]
        and settings["inputs"] == original["panels"]["dev"]
        and proof["selection"] is None,
        "changed challenge inputs",
    )
    if workers is not None:
        fit(root, label, inputs, settings, workers)
    folder = root / "fits" / label
    pred = root / "predictions" / label
    require(common.read_unique(folder / "dev.receipt") == settings, "wrong challenge policy")
    hashes = common.read_unique(folder / "dev.hashes")
    require(hashes.keys() == inputs.keys(), "missing challenger scores")
    before, after = {}, {}
    receipt = detail_panel.binding(settings)
    for row in study.rows_for(root, parent, "dev", "replay"):
        require(row["panel"] == "dev", "wrong parent split")
        before[row["sha"]] = study.option(row, policy["edits"])["complete"]
    for key, prediction in zip(inputs, raw.full_rows(pred, inputs, proof), strict=True):
        fitted = folder / (key + ".json")
        row = common.read_unique(fitted)
        require(
            row["panel"] == "dev"
            and row["sha"] == prediction["sha"] == inputs[key]
            and row["prediction"] == common.digest(pred / fitted.name)
            and row["receipt"] == receipt
            and row["dependency"] is None
            and common.digest(fitted) == hashes[key],
            "unbound challenge fit",
        )
        after[row["sha"]] = row["final"]["complete"]
    result = dict(
        rule9(before, after), tested=True, receipt=receipt, fits=detail_panel.binding(hashes)
    )
    if workers is not None:
        common.freeze(path, result)
    require(common.read_unique(path) == result, "changed Rule 9 result")
    return result


def line_up(parents, passed, available, mismatches=()):
    """Keep seed order. A missing continuation falls back to its own parent."""
    present = [m for m in parents if m in available]
    require(present and present == list(parents[: len(present)]), "incomplete parent sequence")
    if passed:
        require("continued-" + parents[0] in available, "missing first continuation")
    selected, skipped = [], []
    for label in parents:
        longer = "continued-" + label
        if label not in available:
            require(longer not in available, "unverified continuation parent")
            skipped.append(label)
        elif passed and longer in available:
            require(not skipped, "out-of-order continuation")
            selected.append(longer)
        else:
            if passed and label not in mismatches:
                skipped.append(longer)
            selected.append(label)
    return selected, skipped


def budget_proof(root, evidence):
    """Bind the estimate used before the next rental to its private snapshot."""
    snapshot = (root / evidence).resolve()
    require(
        not Path(evidence).is_absolute()
        and snapshot.is_relative_to(root.resolve())
        and snapshot.is_file(),
        "private budget evidence required",
    )
    budget = common.read_unique(snapshot)
    require(
        budget.get("cap") == 8
        and budget.get("shutdown") == 7
        and isinstance(budget.get("basis"), str)
        and budget["basis"].strip()
        and all(type(budget.get(k)) in (int, float) for k in ("spent", "next_cost")),
        "invalid budget evidence",
    )
    spent, estimate = budget["spent"], budget["next_cost"]
    require(
        0 <= spent <= 8 and math.isfinite(estimate) and estimate > 0 and spent + estimate >= 7,
        "need private evidence that the next rental would reach the shutdown threshold",
    )
    return dict(
        spent=spent,
        next_cost=estimate,
        evidence=evidence,
        sha256=common.digest(snapshot),
        cap=8,
        shutdown=7,
    )


def skip(root, frozen, *, evidence=None, create=False):
    """Close Rule 9 only on verified reproduction failure or a documented cap."""
    path = root / "schedule/rule9.json"
    original = frozen["original"]
    label = family(original)[0]
    trial = frozen["challenger"]
    require(
        not any((root / "models" / (trial + ext)).exists() for ext in (".pt", ".json"))
        and not (root / "predictions" / trial / "dev.receipt").exists()
        and not (root / "fits" / trial / "dev.receipt").exists(),
        "cannot waive an attempted challenge",
    )
    if evidence is not None:
        why = dict(reason="budget", budget=budget_proof(root, evidence))
    else:
        proof = replica(root, label, frozen, original["models"][label])
        require(not (proof["same_weights"] and proof["same_history"]), "matching parent")
        why = dict(reason="nonidentical replica", replica=proof)
    result = dict(tested=False, passed=None, schedule=detail_panel.binding(frozen), **why)
    if create:
        common.freeze(path, result)
    require(common.read_unique(path) == result, "untested decision changed")
    return result


def omission(root, skipped, result, *, evidence=None):
    """Require a private cost record bound to the exact omitted runs."""
    path = root / "schedule/omissions.json"
    if not skipped:
        require(evidence is None and not path.exists(), "unexpected budget override")
        return None
    if evidence is None:
        require(path.exists(), "missing eligible models without budget evidence")
        evidence = common.read_unique(path)["evidence"]
    record = dict(budget_proof(root, evidence), omitted=skipped, rule9=detail_panel.binding(result))
    common.freeze(path, record)
    return record


def select(root, original, *, evidence=None):
    frozen = plan(root, original)
    parents = family(original)
    models, policies = original["models"].copy(), original["policies"].copy()
    replicas = {}
    first = frozen["challenger"]
    decision = root / "schedule/rule9.json"
    if decision.exists() and common.read_unique(decision)["tested"] is False:
        budget = common.read_unique(decision).get("budget", {})
        result = skip(root, frozen, evidence=budget.get("evidence"))
    else:
        models[first] = checkpoint(root, first, frozen, models, replicas)
        result = challenge(root, frozen, models[first])
    mismatches = []
    for label in parents[1:]:
        for candidate in (label, "continued-" + label):
            if candidate in models:
                continue
            path = root / "models" / (candidate + ".pt")
            if path.exists() or path.with_suffix(".json").exists():
                require(candidate == label or result["passed"], "continuation without a pass")
                models[candidate] = checkpoint(root, candidate, frozen, models, replicas)
        if (
            result["passed"]
            and "continued-" + label not in models
            and (root / "schedule/replicas" / (label + ".receipt")).exists()
        ):
            proof = replica(root, label, frozen, models[label])
            replicas[label] = proof
            if not (proof["same_history"] and proof["same_weights"]):
                mismatches.append(label)
    full, skipped = line_up(parents, result["passed"], models, mismatches)
    omissions = omission(root, skipped, result, evidence=evidence)
    extra = [] if original["rule10"]["passed"] else [raw.T1]
    allowed = {m: ["test", "train", "shift"] for m in full}
    allowed.update({m: ["test"] for m in extra})
    for label in full:
        policies[label] = policies[parents[0]]
    return dict(
        original,
        models=models,
        policies=policies,
        allowed=allowed,
        ordinary_only=extra,
        rule9=result,
        replicas=replicas,
        mismatched_parents=mismatches,
        omissions=omissions,
        schedule=detail_panel.binding(frozen),
    )


def confirm(root, label, split, workers):
    lock = select_specialist.verify_lock(root)
    require(
        split in ("test", "shift") and split in lock["allowed"].get(label, []),
        "fit outside confirmation plan",
    )
    inputs, settings = config(
        root, label, split, lock["policies"][label], lock["study"], lock["specialist"]
    )
    fit(root, label, inputs, settings, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("plan")
    compare = commands.add_parser("replica")
    compare.add_argument("label", choices=BASE)
    untested = commands.add_parser("skip")
    untested.add_argument("--evidence", help="private budget JSON instead of failed comparison")
    dev = commands.add_parser("dev")
    final = commands.add_parser("confirm")
    final.add_argument("split", choices=("test", "shift"))
    final.add_argument("label", choices=LABELS)
    for command in (dev, final):
        command.add_argument("--workers", type=int, default=2)
    omit = commands.add_parser("omit")
    omit.add_argument(
        "--evidence",
        required=True,
        help="private JSON under root with cap, shutdown, spent, next_cost and basis",
    )
    args = parser.parse_args()
    root = args.root
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.action == "confirm":
        return confirm(root, args.label, args.split, args.workers)
    require(not (root / "selection.json").exists(), "development closed")
    original = select_specialist.parents(root)
    if args.action == "plan":
        frozen = plan(root, original, create=True)
        print(original["rule10"], frozen["challenger"])
    elif args.action == "replica":
        frozen = plan(root, original)
        label = args.label
        if label != family(original)[0]:
            require(
                common.read_unique(root / "schedule/rule9.json")["passed"], "first seed must pass"
            )
        parent = original["models"].get(label)
        if parent is None:
            parent = checkpoint(root, label, frozen, original["models"])
        proof = replica(root, label, frozen, parent, create=True)
        print({k: proof[k] for k in ("same_history", "same_weights", "different", "tensors")})
        require(proof["same_history"] and proof["same_weights"], "stop: parent differs")
    elif args.action == "skip":
        result = skip(root, plan(root, original), evidence=args.evidence, create=True)
        print("Rule 9 untested", result["reason"])
    elif args.action == "dev":
        frozen, digest = authorize_dev(root, "continued-" + family(original)[0], original)
        print(challenge(root, frozen, digest, workers=args.workers))
    else:
        print(select(root, original, evidence=args.evidence)["omissions"]["omitted"])


if __name__ == "__main__":
    main()
