"""Build an offline, case-level comparison of both shared CAD models."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import general_eval as ev  # noqa: E402
from cadbench.general import OUT  # noqa: E402


def records():
    targets = {r["id"]: r["request"] for r in ev.trials()}
    for r in ev.read(OUT / "scores.jsonl"):
        a = r["proposal"]
        yield dict(
            group=r["split"],
            id=r["id"],
            prompt=r["prompt"],
            old=r["previous"],
            ok=r["final"]["all_states"],
            exact=r["final"]["exact"],
            target=targets[r["id"]],
            actual=a.get("request"),
            questions=a.get("questions", []),
            reason=a.get("error") or r["final"].get("error"),
            changes=a.get("repairs", []),
        )
    targets = {(k, r["id"]): r["request"] for k, r, _ in ev.transfer.sources()}
    old = {(r["family"], r["id"]): r["both"] for r in ev.read(ev.OLD / "transfer.jsonl")}
    for r in ev.read(OUT / "transfer.jsonl"):
        key = (r["family"], r["id"])
        a = r["prediction"] or {}
        yield dict(
            group=key[0],
            id=key[1],
            prompt=r["prompt"],
            old=old[key],
            ok=r["both"],
            target=targets[key],
            actual=a.get("request"),
            questions=a.get("questions", []),
            reason=r["error"],
            changes=a.get("repairs", []),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(records())
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    args.output.write_text(
        Path(__file__).with_suffix(".html").read_text().replace("/*CASES*/", data)
    )
    print(len(rows), "cases")


if __name__ == "__main__":
    main()
