"""Render the offline Gen-5 comparison from the checked-in evidence."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import bench5 as b  # noqa: E402
from cadbench.hybrid_native import require  # noqa: E402


def render(output):
    root = ROOT / "results/gen5"

    def read(k):
        return json.loads((root / (k + ".json")).read_text())

    summary = read("summary")
    scores = root / "scores.jsonl"
    rows = b.b.read(scores)
    require(
        summary["scores_sha256"] == b.b.digest(scores)
        and len(rows) == summary["n"]
        and b.totals(rows) == summary["suites"],
        "Changed benchmark records",
    )
    require(all(summary[k] == v for k, v in b.manifest().items()), "Changed model weights")
    human = read("human/source")
    ops = read("ops5")
    for name, source in [("human5.pt", human), ("ops5.pt", ops)]:
        require(
            source["weights_sha256"] == summary["weights"][name], "Mismatched component results"
        )
    blind = read("blind5")
    for r in rows:
        r.pop("prediction", None)
        r.pop("score", None)
    rows.extend(read("composition")["rows"])
    for r in blind["cases"]:
        row = dict(
            suite="independent",
            task=r["task"],
            id=r.get("id", r.get("name", "case")),
            prompt=r["prompt"],
        )
        for m in ("gen4", "gen5"):
            a = r[m]
            row[m] = dict(
                passed=a["ok"],
                returned=a.get("selected") is not None,
                asked=bool(a.get("question")),
                error=a.get("error"),
            )
        rows.append(row)
    data = dict(
        rows=rows,
        history=summary["suites"]["historical/design"],
        human=human["summary"],
        ops=ops["totals"],
        blind=blind["totals"],
    )
    template = Path(__file__).with_suffix(".html").read_text()
    output.write_text(
        template.replace("/*DATA*/", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
