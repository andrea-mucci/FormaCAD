"""Check recovered sketches and snapshot fallbacks using source evidence, interchange and repeated native edits."""

import argparse
import json
from pathlib import Path
import subprocess

from .fixtures import write_json
from .phase1 import ROOT, fingerprint


def qualify(root, repeat):
    comparison = json.loads((root / "comparison.json").read_text())
    exports = json.loads((root / "roundtrip.json").read_text())["records"]
    rows = comparison["records"]
    if len(exports) != 2 * len(rows):
        raise ValueError("incomplete export report")
    if repeat["repeats"] < 10:
        raise ValueError("need ten complete native edit repetitions")
    trials = iter(repeat["records"])
    results = []
    for i, r in enumerate(rows):
        if (
            r.get("history_scope") not in ("original_constraints", "profile_snapshot")
            and r["previous_grade"] != "B"
        ):
            continue
        grade = r["grade"]
        reason = r.get("solver_fallback", r.get("error", ""))
        entry = dict(path=r["path"], sha256=r["sha256"], previous_grade=r["previous_grade"])
        if r.get("history_scope") == "original_constraints":
            trial = next(trials, None)
            if not trial or trial["sha256"] != r["sha256"]:
                raise ValueError("repeat report does not match converted sources")
            n = len(r["tested_patches"])
            entry.update(attempts=trial["attempts"], failures=len(trial["failures"]))
            if trial["attempts"] != repeat["repeats"] * n or trial["failures"]:
                grade = "B" if grade == "A" else grade
                reason = "Repeated native edit failed or is missing"
            if not r.get("constraint_audit") or r["constraint_audit"]["states"] != n + 1:
                raise ValueError("missing source constraint evidence")
        elif grade == "A":
            raise ValueError("upgrade requires recovered source constraints")
        for export, file in zip(
            exports[2 * i : 2 * i + 2], ["part.py", "native/part.FCStd"], strict=True
        ):
            path = root / "converted" / f"{i:05d}" / file
            if (
                not export["ok"]
                or export["passed"] != 1 + len(r["tested_patches"])
                or fingerprint(path) != export["sha256"]
            ):
                grade = "B" if grade == "A" else grade
                reason = "Export replay failed or file changed"
        results.append(dict(**entry, grade=grade, reason=reason, downgraded=grade != r["grade"]))
    if next(trials, None) is not None or not results:
        raise ValueError("unexpected repeat report or empty cohort")
    return dict(
        repeats=repeat["repeats"],
        previous_B=sum(r["previous_grade"] == "B" for r in results),
        upgraded=sum(r["grade"] == "A" and r["previous_grade"] == "B" for r in results),
        records=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="trusted local compare_coverage output after roundtrip")
    a = p.parse_args()
    repeats = a.run / "repeats.json"
    if repeats.exists():
        raise FileExistsError("choose a fresh run to preserve previous repeat evidence")
    proc = subprocess.run(
        [
            ROOT / "scripts/freecad-python",
            ROOT / "scripts/repeat-sketch-edits.py",
            a.run,
            "--output",
            repeats,
        ]
    )
    if proc.returncode not in (0, 1) or not repeats.exists():
        raise RuntimeError("native repeat worker did not finish")
    report = qualify(a.run, json.loads(repeats.read_text()))
    write_json(a.run / "qualification.json", report)
    print(f"Upgraded {report['upgraded']} of {report['previous_B']} previous Grade B entries")
    return int(
        bool(
            proc.returncode
            or any(r["downgraded"] or r["grade"] not in ("A", "B") for r in report["records"])
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
