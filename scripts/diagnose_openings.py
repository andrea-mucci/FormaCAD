"""Identify the baseline's field failures on stored Gen-60 learned development fits."""

import argparse
from collections import Counter
import os
from pathlib import Path

from formacad.eval import opening_evidence
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from scripts import check_readability as common, detail_panel, robust_panel


def run(previous, output):
    common.folder(output)
    diagnostic = common.digest(Path(opening_evidence.__file__))
    common.folder(output / "rows")
    seal = common.read_unique(previous / "dev.json")
    require(
        set(seal) == {detail_panel.key("dev", i) for i in range(1000)}, "wrong development seal"
    )
    grade_files = {}
    diagnostics = []
    failures = Counter()
    by_stock = Counter()
    for key, sha in sorted(seal.items()):
        stored = previous / "scores/base5900/gated" / (key + ".json")
        row = common.read_unique(stored)
        require(
            row["panel"] == "dev" and row["sha"] == sha and row["origin"] == "learned",
            "expected learned development row",
        )
        grade_files[key] = common.digest(stored)
        fit = row["fit"]
        if "trials" not in fit:
            failures["baseline"] += 1
            continue
        old = fit["continuous"]
        info = dict(
            continuous=old,
            diagnostics=dict(
                before=old, baseline_tilt=fit["continuous_tilt"], baseline_trials=fit["trials"]
            ),
        )
        matched = opening_evidence._field_map(row["truth"], old)
        if not matched:
            continue
        path = output / "rows" / (key + ".json")
        proof = dict(sha=sha, learneddraft=grade_files[key], diagnostic=diagnostic)
        if not path.exists():
            if any(abs(a - b) > 1 for a, b, _, _ in matched.values()):
                common.cool()
                meta, obs, _ = detail_panel.read(previous, key, sha)
                require(row["truth"] == meta["truth"], "changed reference")
                try:
                    values = deadline.bounded(
                        90,
                        opening_evidence.numeric_diagnosis,
                        row["truth"],
                        row["decoded"],
                        info,
                        obs,
                        [60, robust_panel.START["dev"] + int(key.rsplit("-", 1)[1])],
                    )
                    result = dict(fields=values)
                except (RuntimeError, TimeoutError) as exc:
                    result = dict(failure=type(exc).__name__)
            else:
                # No coordinate missed tolerance; no oracle or scan probe is needed.
                result = dict(
                    fields=[
                        dict(
                            field=k[0],
                            before=abs(a - b),
                            after=abs(a - b),
                            miss=0,
                            fixed=0,
                            broke=0,
                        )
                        for k, (a, b, _, _) in matched.items()
                    ]
                )
            common.freeze(path, dict(**proof, **result))
        record = common.read_unique(path)
        require(all(record[k] == v for k, v in proof.items()), "changed diagnostic")
        if "failure" in record:
            failures[record["failure"]] += 1
            continue
        values = record["fields"]
        diagnostics.append(values)
        for v in values:
            if "cause" in v:
                by_stock["/".join([old[0][0], v["field"], v["cause"]])] += 1
    fields = opening_evidence.paired_fields(diagnostics)
    summary = dict(
        attempts=len(seal),
        model_seed=5900,
        split="Gen-60 learned development",
        weights=common.digest(previous / "models/base5900.pt"),
        panel=detail_panel.binding(seal),
        grades=detail_panel.binding(grade_files),
        diagnostic=diagnostic,
        failures=dict(failures),
        fields=fields,
        by_stock=dict(by_stock),
    )
    common.freeze(output / "baseline.json", summary)
    return dict(attempts=len(seal), failures=failures, fields=fields, by_stock=by_stock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(run(args.previous, args.output))
