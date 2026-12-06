"""Measure a separate assisted condition with nominal drawing dimensions supplied explicitly."""

import argparse
import json
import os
from pathlib import Path

from . import dimensions40 as d
from .organic16_mesh import check


def run(replay, inspection, arm, output, tolerance):
    hashes = [d.digest(p) for p in (replay / "summary.json", inspection)]
    audit = json.loads(inspection.read_text())
    summary = json.loads((replay / "summary.json").read_text())
    check(arm in summary["weights"] and arm.isalnum(), "unknown replay model")
    count = summary["summary"][arm]["attempts"]
    check(
        count > 0
        and audit["private"] is True
        and audit["inputs"][1] == hashes[0]
        and len(audit["records"]) == count,
        "wrong inspection",
    )
    output.mkdir(parents=True, mode=0o700)
    rows = []
    for i in range(count):
        name = f"case-{i:03}"
        inspected = audit["records"][i]
        check(inspected["index"] == i, "wrong order")
        nominal = inspected["targets"]["draft"]
        # This arm deliberately receives extra information. No fitting uses these test cases.
        target = {k: v[0] for k, v in d.values(nominal).items() if v}
        d.validate(target, tolerance)
        folder = replay / name / arm / "draft"
        row = dict(requested=target, returned=False, before=False, after=False)
        draft = inspected["arms"][arm]["draft"]
        if draft is not None:
            check(
                draft["hashes"] == [d.digest(folder / k) for k in ("part.step", "record.json")],
                "changed draft",
            )
            row["before"] = d.audit.passes(draft["target"], tolerance)
            try:
                report = d.run(folder / "record.json", target, tolerance, output / name)
            except (RuntimeError, ValueError) as exc:
                row["reason"] = str(exc)
            else:
                comparison = d.audit.compare(nominal, report["measured"])
                row.update(
                    returned=True,
                    after=d.audit.passes(comparison, tolerance),
                    max_requested_error_mm=max(
                        abs(x) for v in report["signed_errors_mm"].values() for x in v
                    ),
                    comparison=comparison,
                )
        rows.append(row)
    check(hashes == [d.digest(p) for p in (replay / "summary.json", inspection)], "changed inputs")
    result = dict(
        attempts=count,
        requested_pass=sum(r["returned"] for r in rows),
        full_before=sum(r["before"] for r in rows),
        full_after=sum(r["after"] for r in rows),
    )
    d.organic16.write(
        output / "summary.json",
        dict(
            private=True,
            assisted=True,
            tolerance_mm=tolerance,
            inputs=hashes,
            arm=arm,
            summary=result,
            rows=rows,
        ),
    )
    return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("replay", "inspection", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--tolerance", type=float, required=True)
    print(run(**vars(p.parse_args())))
