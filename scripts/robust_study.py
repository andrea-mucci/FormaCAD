"""Gen-60 decisions and scoring. One durable prediction claim per checkpoint and scan."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import time

from formacad.eval import aligned_study, geometry_v3, resolution
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from formacad.solvers import gated_search, precision
from scripts import (
    check_aligned as prior,
    check_detail,
    check_readability as common,
    detail_panel,
    robust_panel as panel,
)

BASE = tuple(f"base{s}" for s in range(5900, 5904))
CONFIRM = ("test", "shift", "train")
EMPTY = dict(edits=[], questions=[], threshold_mm=0.0)


def choose(base, ordinary, reference, shifted, p4=None, long=None):
    """Integer counts. Ordinary is 1,000 attempted. Both shift totals pool 500 + 500."""
    require(
        len(base) == 4
        and all(
            type(x) is int and 0 <= x <= 1000
            for x in [
                *base,
                ordinary,
                reference,
                shifted,
                *[v for v in (p4, long) if v is not None],
            ]
        ),
        "invalid development counts",
    )
    defects = ordinary >= base[0] - 15 and shifted >= 2 * reference and shifted > 0
    loop = None if p4 is None else p4 >= max(base) + 15
    extended = None if long is None else long >= base[0] + 30
    # The optional experiment changes the schedule, not the architecture.
    return dict(
        rule6=defects,
        rule7=loop,
        extension=extended,
        arm="P4" if loop else "P2",
        defects=defects,
        presentations=4800000 if extended else 2400000,
    )


def targets(raw, final, continuous, rescan):
    t = final["test"]
    require(raw["n"] == t["n"] == 2000 and rescan["n"] == 1000, "missing test or rescan")
    scopes = ("extra", "novel", "scope", "new")
    require(
        all(final[k]["n"] == panel.SIZE[k] for k in scopes)
        and all(continuous[k]["n"] == 500 for k in panel.SHIFTS),
        "incomplete confirmation",
    )
    n = t["returned"]
    return dict(
        K1=t["complete"] >= 1080,
        K2=[
            n >= 560,
            n > 0 and 100 * t["returned_complete"] >= 85 * n,
            n > 0 and 100 * t["returned_geometry_v3"] >= 97 * n,
        ],
        K3=[100 * final[k]["wrong"] <= 2 * final[k]["n"] for k in scopes],
        K4=raw["executable"] >= 1960,
        K5=[
            continuous["ordinary"]["complete"] > 0
            and 5 * continuous[k]["complete"] >= 3 * continuous["ordinary"]["complete"]
            for k in ("correlated", "patch")
        ],
        K6=abs(2 * rescan["exact"] - raw["exact"]) <= 100,
    )


def initialize(path, extra):
    prior.init(path)
    if extra:
        require(check_detail.model.arm == "P4", "only P4 has extra diagnostic passes")
        check_detail.model.rounds = 5


def screen(truth, code):
    if not code:
        return {}
    try:
        return deadline.bounded(90, check_detail.structure, truth, code)
    except (RuntimeError, TimeoutError) as exc:
        return dict(failure=type(exc).__name__)


def evaluate(job, *, admitted=False):
    root, folder, key, sha, mode, policy, passes = job
    path = folder / mode / (key + ".json")
    if path.exists():
        row = common.read_unique(path)
        require(row["sha"] == sha, "changed input")
        return row
    if not admitted:
        common.cool()
    meta, obs, target = detail_panel.read(root, key, sha)
    truth = meta["truth"]
    start = time.monotonic()
    draft = prior.once(folder / key, sha, obs)
    elapsed = time.monotonic() - start
    codes = draft.get("passes", [None] * passes)
    require(len(codes) == passes, "wrong pass count")
    decoded = []
    errors = []
    for code in codes:
        try:
            decoded.append(precision.decode(code))
        except Exception as exc:
            decoded.append(None)
            errors.append(type(exc).__name__)
    raw = decoded[3 if passes == 6 else -1]
    row = dict(**meta, sha=sha, decode_errors=errors, inference_seconds=elapsed, decoded=raw)
    if mode == "screen":
        row["passes"] = [screen(truth, x) for x in decoded]
        row["raw"] = row["passes"][3 if passes == 6 else -1]
    else:
        pitch = float(obs["pitch_mm"])
        cache = {}

        def grade(code):
            token = repr(code)
            if token not in cache:
                try:
                    score = deadline.bounded(150, geometry_v3.grade, truth, code, target)
                except (RuntimeError, TimeoutError) as exc:
                    score = dict(failure=type(exc).__name__)
                score["types"] = resolution.features(
                    truth, code if score.get("executable") else None, pitch
                )
                cache[token] = score
            return dict(cache[token])

        row["raw"] = grade(raw)
        final, info = gated_search.refine(raw, obs, policy=policy)
        row.update(code=final, fit=info)
        for stage, code, prefix, verified in [
            ("continuous", info.get("continuous"), "continuous_", info.get("continuous_accepted")),
            ("final", final, "", info.get("accepted")),
        ]:
            score = grade(code)
            ok = verified  # Routing must survive any subsequent reference-scoring failure.
            score["decision"] = aligned_study.decision(ok, info.get(prefix + "unresolved", []))
            for variant in ("with_local", "without_local"):
                score[variant] = info[prefix + variant] if ok else "refuse"
            row[stage] = score
    common.freeze(path, row)
    return row


def seal(root, split):
    result = {
        detail_panel.key(p, i): common.digest(root / "panel" / (detail_panel.key(p, i) + ".npz"))
        for p, i in panel.plan(split)
    }
    return result


def source():
    base = Path(__file__).resolve().parents[1]
    paths = [
        *base.joinpath("formacad").rglob("*.py"),
        *(
            base / "scripts" / f"{name}.py"
            for name in (
                "robust_study",
                "robust_panel",
                "check_aligned",
                "check_detail",
                "detail_panel",
                "aligned_panel",
                "check_readability",
            )
        ),
    ]
    return detail_panel.binding(
        {str(p.relative_to(base)): common.digest(p) for p in paths if not p.is_symlink()}
    )


def record(root, label, split, policy, inputs):
    path = root / "models" / (label + ".pt")
    import torch

    report = common.read_unique(path.with_suffix(".json"))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    require(
        checkpoint["summary"] == report and checkpoint["arm"] == report["arm"],
        "checkpoint metadata mismatch",
    )
    expected = (
        "defect-" if report.get("defects") else ""
    ) + f"{report['arm']}-192000-{report['examples']}-{report['seed']}"
    if label in BASE:
        require(expected == f"P2-192000-2400000-{label[4:]}", "wrong stored checkpoint")
    else:
        require(label == expected, "mislabeled experiment")
    require(0 < report["ledger"] <= 43200, "invalid GPU ledger")
    require(
        report["arm"] in ("P2", "P4")
        and 5000000 <= report["parameters"] <= 8000000
        and report["peak_reserved_bytes"] < 6000000000
        and report["programs"] == 192000
        and report["steps"] * report["batch_size"] == report["examples"]
        and not report["timing"],
        "invalid model",
    )
    return dict(
        label=label,
        weights=common.digest(path),
        arm=report["arm"],
        seed=report["seed"],
        defects=report.get("defects", False),
        presentations=report["examples"],
        training=report["sha256"],
        split=split,
        panel=detail_panel.binding(inputs),
        source=source(),
        policy=policy,
    )


def authorize(root, receipt, inputs):
    split = receipt["split"]
    require(common.read_unique(root / (split + ".json")) == inputs, "panel differs from local seal")
    if split in CONFIRM:
        selection = common.read_unique(root / "selection.json")
        require(
            selection["panels"][split] == receipt["panel"]
            and selection["source"] == receipt["source"]
            and selection["training"] == receipt["training"],
            "changed experiment",
        )
        require(
            selection["models"].get(receipt["label"]) == receipt["weights"]
            and selection["policy"] == receipt["policy"],
            "unselected model or policy",
        )
    directory = root / "reservations"
    common.folder(directory)
    common.freeze(directory / (receipt["label"] + "-" + split + ".json"), receipt)
    return detail_panel.binding(receipt)


def run(args):
    root, label, split = args.root, args.label, args.split
    require(label.isascii() and label.replace("-", "").isalnum(), "bad label")
    policy = json.loads(args.policy)
    gated_search.validate(policy)
    inputs = seal(root, split)
    receipt = record(root, label, split, policy, inputs)
    if args.action == "reserve":
        return authorize(root, receipt, inputs)
    require(args.token == detail_panel.binding(receipt), "local authorization mismatch")
    if not getattr(args, "temporary", False):
        saved = common.read_unique(root / "reservations" / (label + "-" + split + ".json"))
        require(
            saved == receipt and authorize(root, receipt, inputs) == args.token,
            "missing local reservation",
        )
    folder = root / "scores" / label
    mode = "screen" if split in ("dev", "train") else "fit"
    extra = receipt["arm"] == "P4" and split == "dev"
    passes = 6 if extra else 4 if receipt["arm"] == "P4" else 2
    for p in [folder.parent, folder, folder / mode]:
        common.folder(p)
    with (folder / (split + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        common.freeze(folder / (split + ".binding"), receipt)
        if args.action == "score":
            jobs = ((root, folder, k, v, mode, policy, passes) for k, v in inputs.items())
            for _ in common.pooled(
                evaluate, jobs, args.workers, initialize, (root / "models" / (label + ".pt"), extra)
            ):
                pass
        counts = {}
        transitions = [Counter() for _ in range(passes)]
        seconds = 0.0
        evidence = {}
        for key, sha in inputs.items():
            row = common.read_unique(folder / mode / (key + ".json"))
            saved = common.read_unique(folder / (key + ".draft"))
            require(
                row["sha"] == saved["sha"] == sha == (folder / (key + ".claim")).read_text(),
                "changed prediction",
            )
            evidence[key] = common.digest(folder / mode / (key + ".json"))
            require(row["panel"] == key.rsplit("-", 1)[0], "wrong panel")
            codes = saved.get("passes", [None] * passes)
            require(len(codes) == passes, "wrong pass count")
            try:
                decoded = precision.decode(codes[3 if passes == 6 else -1])
            except Exception:
                decoded = None
            require(row["decoded"] == decoded, "changed decoded draft")
            if mode == "fit":
                for stage, prefix, verified in (
                    ("continuous", "continuous_", row["fit"].get("continuous_accepted")),
                    ("final", "", row["fit"].get("accepted")),
                ):
                    expected = aligned_study.decision(
                        verified, row["fit"].get(prefix + "unresolved", [])
                    )
                    require(row[stage]["decision"] == expected, "reference score changed routing")
            if mode == "screen":
                previous = 0
                for counter, score in zip(transitions, row["passes"], strict=True):
                    exact = score.get("exact", 0)
                    counter.update(
                        n=1, exact=exact, gain=int(exact > previous), loss=int(exact < previous)
                    )
                    previous = exact
            seconds += row["inference_seconds"]
            for stage in ("raw",) if mode == "screen" else ("raw", "continuous", "final"):
                score = row[stage]
                for group in [row["panel"]] + (
                    [row["panel"] + "/" + row["group"]] if row["group"] else []
                ):
                    count = counts.setdefault(stage, {}).setdefault(group, Counter())
                    returned = score.get("decision") == "return"
                    count.update(
                        n=1,
                        returned=int(returned),
                        questions=int(score.get("decision") == "questions"),
                        wrong=int(returned and not score.get("geometry_v3")),
                    )
                    for metric in ("executable", "exact", "complete", "geometry_v3"):
                        count[metric] += score.get(metric, 0)
                        count["returned_" + metric] += returned * score.get(metric, 0)
                    for variant in ("with_local", "without_local"):
                        accepted = score.get(variant) == "return"
                        count[variant] += int(accepted)
                        count[variant + "_wrong"] += int(accepted and not score.get("geometry_v3"))
        summary = dict(
            counts=counts,
            passes=transitions,
            inference_seconds=seconds,
            evidence=detail_panel.binding(evidence),
        )
        common.freeze(folder / (split + ".summary"), summary)
        return len(inputs)


def verified_summary(root, label, split):
    receipt = common.read_unique(root / "reservations" / (label + "-" + split + ".json"))
    run(
        argparse.Namespace(
            root=root,
            label=label,
            split=split,
            action="verify",
            policy=json.dumps(receipt["policy"]),
            token=detail_panel.binding(receipt),
        )
    )
    return common.read_unique(root / "scores" / label / (split + ".summary"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["reserve", "score", "verify"])
    parser.add_argument("label")
    parser.add_argument("split", choices=panel.GROUPS)
    parser.add_argument("--policy", default=json.dumps(EMPTY))
    parser.add_argument(
        "--temporary",
        action="store_true",
        help="Isolated worker only. Validate dispatch digest without copying the authoritative reservation.",
    )
    parser.add_argument("--token")
    parser.add_argument("--workers", type=int, default=1)
    os.umask(0o077)
    print(run(parser.parse_args()))
