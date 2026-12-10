"""Lock Gen-59 choices locally from verified development evidence.

Run winner after short screens. Run schedule after both equal-length screens.
If needs_extension is true, screen the longer run at the printed count and
repeat schedule, or record the budget omission with --drop-extension. Fit the
chosen development model with the printed initial_policy, then run select.
No confirmation input enters this command.
"""

import argparse
import json
import math
import os
from pathlib import Path

from formacad.data.private_io import disable_crash_dumps, read_unique
from formacad.eval import aligned_study as study
from formacad.kernel.axial_program import require
from formacad.solvers import local_search
from scripts import aligned_panel, check_aligned, check_detail, check_readability as common
from scripts.detail_panel import binding, key, read as read_capture
from scripts.supplement_controls import verified


def label(arm, count, presentations):
    return check_detail.name(arm, count, presentations, 5900)


def folder(root, name, policy=None):
    mode = "screen" if policy is None else "fit"
    return root / "scores" / name / (mode + "-" + binding(policy or {}))


def evidence(root, name, policy=None):
    """Recount all attempts against the local seal and original authorization."""
    seal = read_unique(root / "dev.json")
    expected = {key(p, i): p for p, i in aligned_panel.plan("dev")}
    require(seal.keys() == expected.keys(), "incomplete development seal")
    directory = folder(root, name, policy)
    base = directory.parent
    path = root / "reservations" / (name + "-" + binding(policy or {}) + ".json")
    reservation = read_unique(path)
    bound = read_unique(base / "dev.binding")
    require(reservation == dict(bound, policy=policy or {}), "wrong local reservation")
    current = check_aligned.receipt(root, name, "dev", policy or {}, seal)
    require(reservation == current, "development receipt mismatch")
    report_path = root / "models" / (name + ".json")
    report = read_unique(report_path)
    require(report["schedule"] == "warmup-cosine-zero", "unexpected learning schedule")
    require(
        check_detail.train_digest(root, report["programs"]) == bound["training"],
        "training mismatch",
    )
    stages = {"P2": 2, "P3": 3, "P2+DN": 2, "AR": 1}[report["arm"]]
    rows = []
    for case, panel in expected.items():
        row = read_unique(directory / (case + ".json"))
        sha = seal[case]
        require(
            row["panel"] == panel
            and row["sha"] == row["draft"]["sha"] == sha == (base / (case + ".claim")).read_text()
            and row["draft"] == read_unique(base / (case + ".draft"))
            and row["raw"] == row[f"pass{stages}"],
            "changed development row",
        )
        metadata, _, _ = read_capture(root, case, sha)
        require(
            all(row.get(k) == v and k in row for k, v in metadata.items()),
            "changed development labels",
        )
        rows.append(row)
    summary = read_unique(directory / "dev.summary")
    require(study.aggregate(rows, "raw") == summary["raw"], "screen tally mismatch")
    common.freeze(
        directory / "dev.evidence", dict(rows=binding(rows), receipt=binding(reservation))
    )
    stats = summary["raw"]
    study.development(stats)
    dev = stats["dev"]
    audit = dict(
        label=name,
        receipt=binding(reservation),
        report=common.digest(report_path),
        summary=binding(summary),
        seconds=report["seconds"],
        exact=dev["exact"],
        rescan=stats["train"]["exact"],
        one_exact=stats["dev/1"]["exact"],
        one_n=stats["dev/1"]["n"],
        tiny=dev.get("<8", 0),
        tiny_n=dev["<8_n"],
    )
    return stats, report, audit, rows


def winner(root, drop_p3=False):
    short, costs, evidence_by_arm = {}, {}, {}
    for arm in study.ARMS:
        name = label(arm, 96000, 600000)
        if arm == "P3" and drop_p3:
            require(
                not (folder(root, name) / "dev.summary").exists(),
                "cannot drop a completed comparison",
            )
            continue
        stats, report, audit, _ = evidence(root, name)
        short[arm], costs[arm], evidence_by_arm[arm] = stats, report["seconds"], audit
    arm = study.choose(short, costs, drop_p3)
    result = dict(arm=arm, drop_p3=drop_p3, stored_AR=424, minimum=444, short=evidence_by_arm)
    common.freeze(root / "winner.json", result)
    return result


def fall(report):
    """Use exact per-step accumulation rather than crossing block boundaries."""
    tail = report["tail_loss"]
    require(tail["weights"] == [report["steps"] / 20] * 2, "incomplete loss windows")
    means = [s / w for s, w in zip(tail["sums"], tail["weights"], strict=True)]
    require(
        means == tail["means"] and all(math.isfinite(x) and x > 0 for x in means),
        "invalid tail loss",
    )
    delta = (means[0] - means[1]) / means[0]
    require(delta == tail["decline_fraction"], "inconsistent loss decline")
    return delta


def oracle_policy(root):
    rim, add = [verified(root, task) for task in ("rim", "add")]
    require(
        rim["fully_evaluated"] == add["fully_evaluated"] == 500, "finish both local controls first"
    )
    enable = add.get("restored", 0) > 5 * add.get("spurious", 0)
    require(add["enable"] is enable, "inconsistent addition gate")
    return dict(rims=True, add=enable), dict(rim=rim, add=add)


def schedule(root, comparison, drop_extension=False):
    arm = comparison["arm"]
    small, _, shorter, _ = evidence(root, label(arm, 96000, 2400000))
    large, report, larger, _ = evidence(root, label(arm, 192000, 2400000))
    decline = fall(report)
    decision = study.schedule(small, large, decline)
    drop = drop_extension or comparison["drop_p3"]
    name = label(arm, decision["count"], 4800000)
    extended = None
    if (folder(root, name) / "dev.summary").exists():
        require(not drop, "cannot drop a completed extension")
        longer, _, extended, _ = evidence(root, name)
        decision = study.schedule(small, large, decline, longer)
    pending = decision["eligible"] and extended is None and not drop
    status = (
        "evaluated"
        if extended is not None
        else "ineligible"
        if not decision["eligible"]
        else "budget omission"
        if drop
        else "pending"
    )
    return dict(
        arm=arm,
        **decision,
        needs_extension=pending,
        audit=dict(
            rule1=comparison,
            rule2=[shorter, larger],
            rule3=dict(
                status=status,
                extensions_dropped_first=bool(drop),
                rescan_gap=abs(larger["rescan"] - larger["exact"]) / 1000,
                tail_loss=report["tail_loss"],
                extension=extended,
            ),
        ),
    )


def select(root, config):
    require(
        not config["needs_extension"],
        "screen the eligible extension or explicitly record its budget omission",
    )
    policy, controls = oracle_policy(root)
    name = label(config["arm"], config["count"], config["presentations"])
    _, _, audit, rows = evidence(root, name, policy)
    tuning = [row for row in rows if row["panel"] == "dev"]
    require(len(tuning) == 1000, "incomplete tuning set")
    margins = local_search.tune(tuning)
    result = dict(**config, policy=dict(**policy, **margins), controls=controls, tuning=audit)
    common.freeze(root / "selection.json", result)
    return result


def run(root, action, drop_p3=False, drop_extension=False):
    root = root.resolve()
    require(
        not any((p / ".git").exists() for p in (root, *root.parents)), "private output required"
    )
    comparison = winner(root, drop_p3)
    if action == "winner":
        return comparison["arm"]
    config = schedule(root, comparison, drop_extension)
    keys = ("arm", "count", "presentations", "eligible", "needs_extension")
    if action == "schedule":
        result = {k: config[k] for k in keys}
        # Scheduling training does not depend on completion of the independent
        # oracle controls. Fitting and selection do.
        if all(
            (root / "local-controls" / task / "summary.json").exists() for task in ("rim", "add")
        ):
            result["initial_policy"] = oracle_policy(root)[0]
    else:
        require(action == "select", "invalid action")
        selection = select(root, config)
        result = {k: selection[k] for k in (*keys, "policy")}
    return json.dumps(result, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("winner", "schedule", "select"))
    parser.add_argument(
        "--drop-p3", action="store_true", help="budget omission, also drops extension"
    )
    parser.add_argument("--drop-extension", action="store_true", help="budget omission")
    os.umask(0o077)
    disable_crash_dumps()
    print(run(**vars(parser.parse_args())))
