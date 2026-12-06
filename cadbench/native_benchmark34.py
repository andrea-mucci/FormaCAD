"""Replay the public multi-feature fixtures through isolated native export."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from . import native34, sandbox34, tools34

FIXTURES = [
    *(f"{name}/demo" for name in ("context", "frame", "general", "unified", "gen")),
    *(f"gen{i}/demo" for i in range(2, 10)),
    "gen10/conversation/native",
    *(f"gen{i}/demo/native" for i in range(11, 15)),
]


def test_case(item):
    name, root = item
    path = sandbox34.ROOT / "results" / name / "request.json"
    request = json.loads(path.read_text())
    trace = native34.execute(request, root / name)
    event = trace["attempts"][0]
    checks = event.get("inspection", {}).get("checks", [])
    return dict(
        fixture=name,
        passed=bool(trace["accepted"]),
        expected=1 + len(request.get("edits", [])),
        verified=len(checks),
        max_difference=max((row["oracle_relative_difference"] for row in checks), default=None),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(test_case, [(name, args.output) for name in FIXTURES]))
    summary = dict(
        fixtures=len(rows),
        passed=sum(r["passed"] for r in rows),
        expected=sum(r["expected"] for r in rows),
        verified=sum(r["verified"] for r in rows),
    )
    tools34.save(args.output / "summary.json", dict(summary=summary, rows=rows))
    print(summary)
    return int(summary["passed"] != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
