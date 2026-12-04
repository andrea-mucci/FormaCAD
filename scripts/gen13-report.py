"""Build a self-contained comparison from published per-case records."""

import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/gen13"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def data():
    rows = []

    def add(group, r, history=False):
        old, new = r["gen12"], r["gen13"]
        if history:

            def label(v):
                if v["passed"]:
                    return "pass"
                return "asked" if v["asked"] else "incorrect" if v["returned"] else "refused"

            before, after = label(old), label(new)
        else:
            before, after = old["outcome"], new["outcome"]
        key = "passed" if history else "ok"
        rows.append(
            dict(
                group=group,
                suite=r["suite"],
                text=r.get("prompt") or r["text"],
                before=before,
                after=after,
                old=old[key],
                new=new[key],
                route=r.get("route") or new.get("route") or "",
                error=new.get("error", ""),
            )
        )

    for line in (ROOT / "scores.jsonl").read_text().splitlines():
        add("Historical", json.loads(line), True)
    for group, name in [("Earlier wording", "wording"), ("New wording", "language_combined")]:
        for row in read(name)["rows"]:
            add(group, row)
    assert Counter(r["group"] for r in rows) == {
        "Historical": 1249,
        "Earlier wording": 372,
        "New wording": 188,
    }
    q = read("clarify")
    h = read("human")["test"]
    repair = read("repair")["paired"]["totals"]
    return dict(
        rows=rows,
        prior=q["prior"]["passed"],
        numeric=read("clarify_numeric")["prior"]["passed"],
        patterns=q["patterns"]["passed"],
        followups=sum(bool(r.get("followup")) for r in q["prior"]["rows"]),
        targeted=h["targeted"],
        role=h["model"],
        single=repair["single"]["found"],
        pair=repair["pair"]["found"],
        fresh=read("language_combined")["totals"],
        audit=read("audit")["verified_files"],
        native=sum(read(k + "/verification")["comparisons_passed"] for k in ("loft", "sweep")),
    )


def render():
    payload = json.dumps(data(), ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return Path(__file__).with_name("gen13-report.html").read_text().replace("/*DATA*/", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(render())
