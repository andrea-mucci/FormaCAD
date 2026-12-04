"""Pair the new reconstruction and edit evidence with release 25a4417."""

import argparse
import hashlib
from pathlib import Path
import runpy
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.corpus import read_rows, code_digest  # noqa: E402
from cadbench.fixtures import write_json, write_rows  # noqa: E402

common = runpy.run_path(str(ROOT / "scripts/community-report.py"))
read = common["read"]
require = common["require"]


def trials(report):
    result = {}
    for r in report["records"]:
        key = (r["path"], r["sha256"])
        require(key not in result, "duplicate trials")
        result[key] = r["trials"]
    return result


def compare(rows, old, new):
    common["attach_edits"](rows, new)
    before, after = trials(old), trials(new)
    paired = fixed = lost = 0
    changed = []
    for row in rows:
        key = row["path"], row["sha256"]
        if key not in before:
            continue
        a = before.pop(key)
        b = after.get(key, [])
        n = sum(t["passed"] for t in a)
        row["probe_display"] = f"{n}/{len(a)} → " + row.get("probe_result", "—")
        if len(a) != 2 or [t["set"] for t in a] != [t["set"] for t in b]:
            changed.append(row["path"])
            continue
        paired += 1
        passed = all(t["passed"] for t in b)
        fixed += n != 2 and passed
        lost += n == 2 and not passed
    require(not before, "unknown historical source")
    return dict(
        **common["counts"](rows),
        previous_b_both=old["both_passed"],
        identical_probe_pairs=paired,
        now_both_pass=fixed,
        no_longer_both_pass=lost,
        unpaired=changed,
        attempts=new["attempts"],
        passed=new["passed"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dashboard", type=Path)
    p.add_argument("--reports", type=Path, default=ROOT / "results/phase1-pilot")
    a = p.parse_args()
    out = a.reports
    base = ROOT / "results/phase1-community"
    frozen = ROOT / "results/phase1-pilot"
    saved = ROOT / "results/phase1-recovery"
    samples = [
        (
            "community",
            ROOT / "results/phase1-corpus/inventory.jsonl",
            base / "report.json",
            base / "edits.json",
            saved / "report.json",
        ),
        (
            "printer",
            base / "holdout.jsonl",
            base / "holdout-report.json",
            base / "holdout-edits.json",
            saved / "holdout.json",
        ),
        (
            "tk",
            frozen / "tk.jsonl",
            frozen / "tk-base.json",
            frozen / "tk-base-edits.json",
            frozen / "tk-saved.json",
        ),
    ]
    all_rows = []
    counts = {}
    measured = read(frozen / "measured-code.json")
    versions = {read(out / f"{name}.json")["implementation_sha256"] for name, *_ in samples}
    require(len(versions) == 1, "mixed benchmark versions")
    if versions != {code_digest()}:
        files = measured["files"]
        digest = hashlib.sha256(
            b"".join(Path(p).name.encode() + b"\0" + bytes.fromhex(h) for p, h in files.items())
        ).hexdigest()
        require(
            versions == {digest} and digest == measured["implementation_sha256"],
            "unrecognized implementation",
        )
        actual = {
            str(p.relative_to(ROOT))
            for p in (ROOT / "cadbench").glob("*.py")
            if p.name != "corpus.py"
        } | {"scripts/freecad-python"}
        # Independent experiments were added after this frozen benchmark.
        later = {
            f"cadbench/{name}.py"
            for name in (
                "hybrid",
                "hybrid_data",
                "hybrid_eval",
                "hybrid_geometry",
                "hybrid_model",
                "hybrid_native",
                "hybrid_native_fc",
                "language",
                "language_data",
                "language_eval",
                "placement",
                "author_study",
                "binding",
                "binding_eval",
                "cad_request",
                "machining",
                "position",
                "position_data",
                "position_eval",
                "kernel_data",
                "position_plus",
                "position_plus_eval",
                "relative",
                "relative_data",
                "relative_eval",
                "relative_plus",
                "relative_plus_eval",
                "seat",
                "seat_data",
                "seat_eval",
                "unified",
                "unified_geometry",
                "unified_data",
                "unified_eval",
                "unified_transfer",
                "unified_replay",
            )
        }
        require(actual - later == set(files), "implementation file set changed")
        for p, h in files.items():
            if p in ("cadbench/synthetic_parts.py", "cadbench/tiny_cad.py"):
                require(
                    hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                    in (h, measured["independent_release_files"][p]),
                    "unrecognized non-import module",
                )
            else:
                require(
                    hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h,
                    "conversion code changed",
                )
    for name, inv, old, edits, recovery in samples:
        current = out / f"{name}.json"
        rows = common["join"](name, inv, old, current, recovery)
        counts[name] = compare(rows, read(edits), read(out / f"{name}-edits.json"))
        all_rows.extend(rows)
    hashes = {r["sha256"] for r in all_rows}
    prior = {r["sha256"] for r in read_rows(ROOT / "results/sources/inventory.jsonl")}
    require(len(hashes - prior) == len(all_rows), "duplicate or overlapping files")
    require(all(r["training_approved"] is False for r in all_rows), "real training admission")
    write_rows(out / "evaluation.jsonl", all_rows)
    write_json(out / "comparison.json", counts)
    if a.dashboard:
        common["dashboard"](a.dashboard, all_rows, pilot=True)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
