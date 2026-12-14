"""Select one development policy per family and bind one local confirmation."""

import argparse
from collections import Counter
import os
from pathlib import Path
import time

from formacad.eval import opening_evidence, return_policy
from formacad.inspect import scan_screen
from formacad.kernel.axial_program import require
from formacad.solvers import specialist_edits as edits
from scripts import aperture_predict as raw, check_readability as common, detail_panel
from scripts import (
    numeric_gates,
    select_aperture,
    specialist_panel as panel,
    specialist_study as study,
)

FAMILIES = numeric_gates.FAMILIES


def source():
    root = Path(__file__).resolve().parents[1]
    paths = [*root.joinpath("formacad").rglob("*.py"), *root.joinpath("scripts").glob("*.py")]
    return detail_panel.binding({str(p.relative_to(root)): common.digest(p) for p in paths})


def candidates(rows):
    """Gate one action at a time. Never use scope labels to measure exact-program gains."""
    empty = dict(change=None, none=None, extra=[])
    paths = [(empty, [])]
    for name in ("change", "none", *edits.EXTRA):
        following = []
        for before, history in paths:
            original = [study.option(row, before)["exact"] for row in rows]
            accepted, trials = [], []
            axis = {"change": edits.CHANGE[1:], "none": edits.NONE[1:]}.get(name, (True,))
            for threshold in axis:
                trial = dict(before)
                if name in edits.EXTRA:
                    trial["extra"] = [*before["extra"], name]
                else:
                    trial[name] = threshold
                updated = [study.option(row, trial)["exact"] for row in rows]
                gate = opening_evidence.edit_gate(original, updated)
                trials.append(dict(threshold=threshold, **gate))
                if gate["passed"]:
                    accepted.append(trial)
            for option in accepted or [before]:
                following.append((option, [*history, dict(name=name, trials=trials)]))
        paths = following
    return paths


def decide(records, policy):
    result = Counter()
    for row in records:
        choice = study.option(row, policy["edits"])
        returned = return_policy.route(choice, policy) == "return"
        result.update(
            n=1,
            continuous=row["variants"][0]["complete"],
            exact=choice["exact"],
            complete=choice["complete"],
            returned=int(returned),
            typed=int(returned and choice["complete"]),
            v3=int(returned and choice["geometry_v3"]),
            failed=int(bool(row.get("failure") or study.scorer_failure(choice))),
        )
    return dict(result)


def calibrate(root, family):
    start = time.monotonic()
    require(not (root / "selection.json").exists(), "development closed")
    common.folder(root / "gates")
    labels = FAMILIES[family]
    ordinary = {m: list(study.rows_for(root, m, "dev", "replay")) for m in labels}
    dev = [r for m in labels for r in ordinary[m]]
    scope = [r for m in labels for r in study.rows_for(root, m, "devscope", "replay")]
    require(
        len(dev) == 1000 * len(labels) and all(r["panel"] == "dev" for r in dev),
        "wrong family pool",
    )
    require(
        Counter(r["panel"] for r in scope)
        == {p: len(labels) * panel.SIZE[p] for p in panel.DEV_SCOPE},
        "scope missing",
    )
    results = []
    for option, gates in candidates(dev):
        common.cool()
        rows = [dict(study.option(r, option), panel=r["panel"]) for r in dev + scope]
        verifier = {
            mode: scan_screen.support_gate(
                ((r["inspection"], r["complete"], r["geometry_v3"]) for r in rows[: len(dev)]),
                mode,
            )
            for mode in scan_screen.VERIFIERS
        }
        candidate = return_policy.search(rows, {k: v["enabled"] for k, v in verifier.items()})
        candidate["policy"]["edits"] = option
        candidate.update(edit_gates=gates, verifier=verifier)
        results.append(candidate)
        print(family, option, candidate["result"]["tier"], flush=True)
    chosen = return_policy.merge(results)
    policy = chosen["policy"]
    policy["numeric"] = common.read_unique(root / "numeric" / (family + ".json"))["enabled"]
    individual = {label: decide(records, policy) for label, records in ordinary.items()}
    for key, column in (("typed", "complete"), ("v3", "v3"), ("returned", "returned")):
        require(
            sum(r[key] for r in individual.values()) == chosen["result"][column],
            "return objective disagrees with routed drafts",
        )
    for p, count in chosen["result"]["scope"].items():
        selected = (study.option(r, policy["edits"]) for r in scope if r["panel"] == p)
        require(
            sum(
                return_policy.route(r, policy) == "return" and not r["geometry_v3"]
                for r in selected
            )
            == count["wrong"],
            "scope replay mismatch",
        )
    chosen.update(
        seeds=individual,
        candidates=len(results),
        development=development_digest(root, labels),
        seconds=time.monotonic() - start,
    )
    common.freeze(root / "gates" / (family + ".json"), chosen)
    print(individual, flush=True)


def development_digest(root, labels):
    paths = [root / "specialist/probe.json"]
    for label in labels:
        for split in ("dev", "devscope"):
            for stage in ("fitted", "replay"):
                for suffix in ("hashes", "receipt"):
                    paths.append(root / stage / label / (split + "." + suffix))
    return detail_panel.binding({str(p.relative_to(root)): common.digest(p) for p in paths})


def rule10(p2, t1):
    require(
        len(p2) == 3 and all(r["n"] == 1000 for r in [*p2, t1]), "expected four complete panels"
    )
    difference = t1["complete"] - max(r["complete"] for r in p2)
    return dict(gain_pp=difference / 10, passed=difference >= 15)


def parents(root):
    """Reconstruct the original four-seed decision before any longer schedule."""
    checks = common.read_unique(root / "checks/splits.json")
    gates = {f: common.read_unique(root / "gates" / (f + ".json")) for f in FAMILIES}
    models, policies = {}, {}
    probe = common.read_unique(root / "specialist/probe.json")
    digest = common.digest(root / "specialist" / (probe["selected"] + ".pt"))
    require(probe["weights"] == digest, "changed selected specialist")
    head = common.read_unique(root / "specialist" / (probe["selected"] + ".json"))
    require(head["weights"] == digest and head["parameters"] <= 600000, "wrong head")
    predictor = None
    for family, labels in FAMILIES.items():
        gate = gates[family]
        require(gate["development"] == development_digest(root, labels), "changed policy inputs")
        require(set(gate["seeds"]) == set(labels), "wrong calibration pool")
        for label in labels:
            for stage in ("fitted", "replay"):
                for split in ("dev", "devscope"):
                    receipt = common.read_unique(root / stage / label / (split + ".receipt"))
                    study.check_development(root, label, receipt)
            path = root / "models" / (label + ".pt")
            report = common.read_unique(path.with_suffix(".json"))
            require(report["parameters"] + head["parameters"] <= 8000000, "combined parameter cap")
            models[label] = common.digest(path)
            for split in ("dev", "devscope"):
                _, proof = study.inputs_for(root, label, split)
                require(
                    proof["weights"] == models[label] and predictor in (None, proof["predictor"]),
                    "changed model or prediction code",
                )
                predictor = proof["predictor"]
            policies[label] = gate["policy"]
    decision = rule10(list(gates["P2"]["seeds"].values()), gates["T1"]["seeds"][raw.T1])
    for split in panel.GROUPS:
        require(
            checks["panels"][split]
            == detail_panel.binding(common.read_unique(root / (split + ".json"))),
            "panel changed",
        )
    return dict(
        models=models,
        policies=policies,
        predictor=predictor,
        panels=checks["panels"],
        head_parameters=head["parameters"],
        specialist=digest,
        rule10=decision,
        gates={f: common.digest(root / "gates" / (f + ".json")) for f in gates},
    )


def selection(root):
    from scripts import schedule_challenge

    original = parents(root)
    for label, digest in original["models"].items():
        _, proof = study.inputs_for(root, label, "diagnosis")
        require(
            proof["weights"] == digest and proof["predictor"] == original["predictor"],
            "changed diagnostic source",
        )
    return dict(schedule_challenge.select(root, original), study=source())


def verify_lock(root):
    lock = common.read_unique(root / "selection.json")
    require(lock == selection(root), "frozen study changed")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("splits", "P2", "T1", "lock", "verify"))
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "splits":
        checks = select_aperture.split_check(args.root, protocol=panel)
        print(checks["captures"], checks["designs"], checks["scope_shapes"])
    elif args.action in FAMILIES:
        calibrate(args.root, args.action)
    elif args.action == "lock":
        for label in (*raw.BASE, raw.T1):
            require(
                sum(1 for _ in study.rows_for(args.root, label, "diagnosis")) == 300,
                "incomplete diagnostics",
            )
        lock = selection(args.root)
        common.freeze(args.root / "selection.json", lock)
        print(lock["rule10"])
    else:
        verify_lock(args.root)


if __name__ == "__main__":
    main()
