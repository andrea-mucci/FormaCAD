"""Aggregate-only retrospective audit. Never promotes, relabels or trains on any record."""

import argparse
from collections import Counter
import json
from pathlib import Path

from formacad.eval import real


def require(condition):
    if not condition:
        raise ValueError("pool evidence is incomplete or inconsistent")


def screened(row):
    """Conservative legacy aperture screen. Separate licence releases still required."""
    info = row["provenance"]
    rights = info["rights"]
    return (
        info.get("intended_use") == "training"
        and row["split"] == info["split"] == "train"
        and info["status"] == "reviewed"
        and info["parent_asset_ids"] == []
        and rights.get("license") in ("CC BY-SA 4.0", "CC BY 4.0", "MIT")
        and rights.get("acquisition") == rights.get("local_training") == "allow"
        and rights.get("redistribution") == rights.get("weight_release") == "deny"
    )


def concentration(counts):
    total = sum(counts)
    return {
        "meshes": total,
        "creator_groups": len(counts),
        "largest": max(counts, default=0),
        "effective_groups": total**2 / sum(n * n for n in counts) if total else None,
    }


def describe(rows, owners):
    counts = list(Counter(owners[real.key(row)] for row in rows).values())
    units = Counter(row["provenance"].get("units") for row in rows)
    scales = [row["provenance"].get("scale_verified") for row in rows]
    require(all(x is None or type(x) is bool for x in scales))
    return {
        **concentration(counts),
        "units_mm": units["mm"],
        "units_m": units["m"],
        "units_other_or_missing": len(rows) - units["mm"] - units["m"],
        "scale_verified": scales.count(True),
        "scale_unverified": scales.count(False),
        "scale_unspecified": scales.count(None),
        "step_metadata_present": sum(bool(r["provenance"].get("step")) for r in rows),
        "cap_five_scenario": concentration([min(n, 5) for n in counts]),
    }


def audit(rows, trained, panel):
    by_key = {real.key(row): row for row in rows}
    require(len(by_key) == len(rows) and trained and trained <= by_key.keys())
    groups = real.creator_groups(rows)
    owners = {}
    for row in rows:
        names = real.creator_keys(row)
        identities = real.identity(row)
        require(len(names) == 2 and len(identities) == 8 and all(v for _, v in identities))
        owners[real.key(row)] = groups[names[0]]
    candidates, evaluation, reserve = [], [], []
    for row in rows:
        role = row["provenance"].get("intended_use")
        target = (
            candidates
            if role == "training"
            else evaluation
            if role == "evaluation_only"
            else reserve
        )
        target.append(row)
    require(panel and panel <= set(map(real.key, evaluation)))
    protected = evaluation + reserve
    blocked = {item for row in protected for item in real.identity(row)}
    excluded = {owners[real.key(row)] for row in protected}
    separated = [
        row
        for row in candidates
        if owners[real.key(row)] not in excluded and not real.identity(row) & blocked
    ]
    accepted = [row for row in separated if screened(row)]
    require(trained <= set(map(real.key, accepted)))
    return {
        "schema": "formacad.pool.audit.v1",
        "standing_evaluation_checked": len(panel),
        "evaluation_with_legacy_train_tag": sum(r["split"] == "train" for r in evaluation),
        "training_role_blocked_by_overlap": len(candidates) - len(separated),
        "inventory": describe(rows, owners),
        "evaluation_only": describe(evaluation, owners),
        "other_or_undeclared_role": describe(reserve, owners),
        "training_role": describe(candidates, owners),
        "screened": describe(accepted, owners),
        "released_for_training": describe([by_key[k] for k in trained], owners),
        "screened_unused": describe([r for r in accepted if real.key(r) not in trained], owners),
    }


def run(index_list, training, standing):
    rows, sources = real.inventory(index_list)
    panel = real.frozen(standing)
    evidence = real.read(standing / "panel.json")
    require(sources == evidence["sources"])
    require([real.file_hash(path) for path in training] == evidence["training"])
    selected, _ = real.select(rows, size=len(panel))
    require(
        [(group, real.key(row)) for group, row in selected]
        == [(r["group"], r["key"]) for r in panel]
    )
    result = audit(rows, real.training_keys(training), {r["key"] for r in panel})
    return dict(result, inventories=len(sources), releases=len(training))


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid audit arguments. Use --help for the required inputs.\n")


def main(argv=None):
    parser = Parser(description=__doc__)
    parser.add_argument("--index-list", type=Path, required=True)
    parser.add_argument("--training", nargs="+", type=Path, required=True)
    parser.add_argument("--standing", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = run(args.index_list, args.training, args.standing)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except Exception:
        parser.exit(1, "Audit refused. Check frozen inputs, rights and split separation locally.\n")


if __name__ == "__main__":
    main()
