"""Render an offline Gen-14 comparison using the committed benchmark records."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/gen14"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def collect():
    rows = []
    versions = ("gen13", "gen14", "reader14")
    orders = defaultdict(dict)
    for name, title in [
        ("fresh", "New order tests"),
        ("language_combined", "Gen-13 challenge"),
        ("wording", "Earlier wording"),
    ]:
        for r in read(name)["rows"]:
            values = {
                v: dict(
                    passed=r[v]["ok"],
                    outcome=r[v]["outcome"],
                    route=r[v].get("route"),
                    reason=r[v].get("error"),
                )
                for v in versions
            }
            rows.append(dict(group=title, suite=r["suite"], prompt=r["text"], scores=values))
            if name == "fresh" and r["suite"].startswith("order_"):
                orders[str(r["pair"])][r["suite"][6:]] = len(rows) - 1
    if len(orders) != 30 or any(len(row) != 6 for row in orders.values()):
        raise ValueError("Incomplete order comparison")
    for line in (ROOT / "scores.jsonl").read_text().splitlines():
        r = json.loads(line)
        scores = {}
        for v in versions[:2]:
            item = r[v]
            outcome = (
                "pass"
                if item["passed"]
                else "asked"
                if item["asked"]
                else "incorrect"
                if item["returned"]
                else "refused"
            )
            scores[v] = dict(
                passed=item["passed"],
                outcome=outcome,
                route=r["route" if v == "gen14" else "previous_route"],
            )
        rows.append(dict(group="Historical", suite=r["suite"], prompt=r["prompt"], scores=scores))
    return dict(
        rows=rows,
        orders=orders,
        spatial=read("spatial")["totals"],
        advanced=read("advanced")["totals"],
        before=read("advanced_before")["totals"]["prose"],
        after=read("advanced_combined")["totals"]["prose"],
    )


def render():
    payload = json.dumps(
        collect(), ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    return Path(__file__).with_name("gen14-report.html").read_text().replace("/*DATA*/", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(render())
